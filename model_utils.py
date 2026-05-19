import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM

from pipeline_config import EMBED_MODEL, GEN_MODEL

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True

_embed_tokenizer = None
_embed_model = None

_gen_tokenizer = None
_gen_model = None


def get_device():
    return DEVICE


def get_embed_tokenizer():
    global _embed_tokenizer
    if _embed_tokenizer is None:
        _embed_tokenizer = AutoTokenizer.from_pretrained(EMBED_MODEL)
    return _embed_tokenizer


def get_embed_model():
    global _embed_model
    if _embed_model is None:
        model = AutoModel.from_pretrained(EMBED_MODEL)

        if torch.cuda.device_count() > 1:
            model = torch.nn.DataParallel(model)

        _embed_model = model.to(DEVICE)
        _embed_model.eval()
    return _embed_model


def get_gen_tokenizer():
    global _gen_tokenizer
    if _gen_tokenizer is None:
        _gen_tokenizer = AutoTokenizer.from_pretrained(GEN_MODEL)
    return _gen_tokenizer


def get_gen_model():
    global _gen_model
    if _gen_model is None:
        _gen_model = AutoModelForCausalLM.from_pretrained(
            GEN_MODEL,
            dtype=torch.bfloat16,
            device_map="auto",
            low_cpu_mem_usage=True
        )
        _gen_model = torch.compile(_gen_model)
        _gen_model.eval()
    return _gen_model


def mean_pooling(model_output, attention_mask):
    token_embeddings = model_output.last_hidden_state
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()

    summed = torch.sum(token_embeddings * input_mask_expanded, dim=1)
    counts = torch.clamp(input_mask_expanded.sum(dim=1), min=1e-9)

    return summed / counts


def embed_texts(texts, batch_size=512):
    tokenizer = get_embed_tokenizer()
    model = get_embed_model()

    embeddings = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]

        encoded = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt"
        )

        encoded = {k: v.to(DEVICE, non_blocking=True) for k, v in encoded.items()}

        with torch.inference_mode():
            model_output = model(**encoded)

        if isinstance(model_output, tuple):
            model_output = model_output[0]

        emb = mean_pooling(model_output, encoded["attention_mask"])
        emb = F.normalize(emb, p=2, dim=1)

        embeddings.append(emb.detach().cpu().to(torch.float32).numpy())
    return np.vstack(embeddings)


def embed_query(text):
    tokenizer = get_embed_tokenizer()
    model = get_embed_model()

    encoded = tokenizer(
        text,
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors="pt"
    )

    encoded = {k: v.to(DEVICE) for k, v in encoded.items()}

    with torch.inference_mode():
        model_output = model(**encoded)

    emb = mean_pooling(model_output, encoded["attention_mask"])
    emb = F.normalize(emb, p=2, dim=1)

    return emb.cpu().numpy().astype("float32")[0]


def generate_text(prompt, max_new_tokens, temperature=0.3, top_p=0.9):
    tokenizer = get_gen_tokenizer()
    model = get_gen_model()

    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    )

    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            use_cache=True
        )

    prompt_len = inputs["input_ids"].shape[1]
    generated = tokenizer.decode(outputs[0][prompt_len:], skip_special_tokens=False).strip()

    return generated.split("</think>")[-1].rstrip("</s>").strip()
