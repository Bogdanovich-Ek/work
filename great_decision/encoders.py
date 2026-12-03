import torch
from transformers import BertModel, BertTokenizerFast, CLIPImageProcessor, CLIPVisionModel

from .config import CFG, DEVICE


def clip_to_320(model):
    with torch.no_grad():
        pe = model.embeddings.position_embedding.weight
        cls_pe, grid_pe = pe[:1], pe[1:]
        g = int(round(grid_pe.shape[0] ** 0.5))
        ng = CFG.IMG_SIZE // 32
        grid = grid_pe.reshape(g, g, -1).permute(2, 0, 1).unsqueeze(0)
        grid = torch.nn.functional.interpolate(grid.float(), size=(ng, ng),
                                               mode="bicubic", align_corners=False).to(grid_pe.dtype)
        model.embeddings.position_embedding.weight.data = torch.cat(
            [cls_pe, grid.squeeze(0).permute(1, 2, 0).reshape(ng * ng, -1)], dim=0)
        if hasattr(model.embeddings, "position_ids"):
            model.embeddings.position_ids = torch.arange(ng * ng + 1).unsqueeze(0).to(pe.device)
    model.config.image_size = CFG.IMG_SIZE
    return model


def load_bert():
    tok = BertTokenizerFast.from_pretrained(CFG.TXT_ENCODER)
    bert = BertModel.from_pretrained(CFG.TXT_ENCODER).eval().to(DEVICE)
    return tok, bert


def pool_opt_emb(tok, msk):
    m = msk.unsqueeze(-1).to(tok.dtype)
    return (tok * m).sum(1) / m.sum(1).clamp(min=1.0)


class Encoders:
    def __init__(self):
        self.img_proc = CLIPImageProcessor(size={"shortest_edge": CFG.IMG_SIZE},
                                           crop_size={"height": CFG.IMG_SIZE, "width": CFG.IMG_SIZE})
        self.img_enc = clip_to_320(CLIPVisionModel.from_pretrained(CFG.IMG_ENCODER).eval().to(DEVICE))
        self.txt_tok = BertTokenizerFast.from_pretrained(CFG.TXT_ENCODER)
        self.txt_enc = BertModel.from_pretrained(CFG.TXT_ENCODER).eval().to(DEVICE)
        grid = CFG.IMG_SIZE // 32
        print(f"CLIP: {CFG.IMG_SIZE}px, img-сетка {grid}x{grid} = {grid * grid} токенов")

    def to(self, dev):
        self.img_enc.to(dev)
        self.txt_enc.to(dev)

    def eval(self):
        self.img_enc.eval()
        self.txt_enc.eval()

    @torch.no_grad()
    def encode_batch(self, px, ids, msk):
        img = self.img_enc(pixel_values=px.to(DEVICE), interpolate_pos_encoding=True).last_hidden_state[:, 1:, :]
        txt = self.txt_enc(input_ids=ids.to(DEVICE), attention_mask=msk.to(DEVICE)).last_hidden_state
        return img, txt

    @torch.no_grad()
    def qa_parts(self, b):
        opt_emb = pool_opt_emb(
            self.txt_enc(input_ids=b["opt_ids"], attention_mask=b["opt_msk"]).last_hidden_state, b["opt_msk"])
        q_emb = pool_opt_emb(
            self.txt_enc(input_ids=b["q_ids"], attention_mask=b["q_msk"]).last_hidden_state, b["q_msk"])
        return opt_emb, q_emb
