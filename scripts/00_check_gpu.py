import time
import gc
import torch
from sentence_transformers import SentenceTransformer, CrossEncoder

EMBED_MODEL = "AITeamVN/Vietnamese_Embedding"
RERANK_MODEL = "AITeamVN/Vietnamese_Reranker"


def get_vram_gb():
    allocated = torch.cuda.memory_allocated() / (1024 ** 3)
    reserved = torch.cuda.memory_reserved() / (1024 ** 3)
    return allocated, reserved


def load_reranker_fp16(model_name: str, device: str):
    try:
        return CrossEncoder(
            model_name,
            device=device,
            model_kwargs={"torch_dtype": torch.float16},
        )
    except TypeError:
        return CrossEncoder(
            model_name,
            device=device,
            automodel_args={"torch_dtype": torch.float16},
        )


def main():
    print("=" * 60)
    print(f"PyTorch version : {torch.__version__}")
    print(f"CUDA available  : {torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        print("[CẢNH BÁO] Chưa nhận GPU CUDA! Hãy kiểm tra lại bước cài PyTorch cu124.")
        return

    gpu_name = torch.cuda.get_device_name(0)
    total_vram = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    print(f"GPU             : {gpu_name} ({total_vram:.2f} GB VRAM)")
    print("=" * 60)

    # 1. Nạp Embedding Model (FP16)
    t0 = time.time()
    print(f"\n[1/2] Đang nạp {EMBED_MODEL} (FP16)...")
    embed_model = SentenceTransformer(
        EMBED_MODEL,
        device="cuda",
        model_kwargs={"torch_dtype": torch.float16},
    )
    alloc, resv = get_vram_gb()
    print(f"  -> Xong trong {time.time() - t0:.1f}s | VRAM đang dùng: {alloc:.2f} GB (Reserved: {resv:.2f} GB)")

    # 2. Nạp Reranker Model (FP16) song song
    t0 = time.time()
    print(f"\n[2/2] Đang nạp {RERANK_MODEL} (FP16)...")
    reranker = load_reranker_fp16(RERANK_MODEL, device="cuda")
    alloc, resv = get_vram_gb()
    print(f"  -> Xong trong {time.time() - t0:.1f}s | Tổng VRAM 2 model: {alloc:.2f} GB (Reserved: {resv:.2f} GB)")

    # 3. Benchmark tốc độ Encode + Rerank với câu hỏi Luật Giao thông
    query = "Đi xe máy vượt đèn đỏ bị phạt bao nhiêu tiền và trừ mấy điểm bằng lái?"
    candidates = [
        "Phạt tiền từ 4.000.000 đồng đến 6.000.000 đồng đối với người điều khiển xe mô tô, xe gắn máy không chấp hành hiệu lệnh của đèn tín hiệu giao thông; bị trừ 04 điểm giấy phép lái xe.",
        "Người lái xe ô tô phải thắt dây đai an toàn tại những vị trí có trang bị dây đai an toàn khi xe đang chạy.",
        "Phạt tiền từ 2.000.000 đồng đến 3.000.000 đồng đối với người điều khiển xe mô tô đi ngược chiều của đường một chiều.",
    ]

    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
        t_emb = time.time()
        q_vec = embed_model.encode(query, normalize_embeddings=True)
        c_vecs = embed_model.encode(candidates, normalize_embeddings=True)
        emb_ms = (time.time() - t_emb) * 1000

        t_rr = time.time()
        scores = reranker.predict([[query, c] for c in candidates])
        rr_ms = (time.time() - t_rr) * 1000

    peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 3)
    print("\n" + "=" * 60)
    print(f"Tốc độ Embed (1 query + 3 docs) : {emb_ms:.1f} ms (dim={len(q_vec)})")
    print(f"Tốc độ Rerank (3 cặp)           : {rr_ms:.1f} ms")
    print(f"Peak VRAM khi suy luận          : {peak_vram:.2f} GB")
    print("\nKết quả chấm điểm Reranker:")
    for score, text in sorted(zip(scores, candidates), reverse=True):
        print(f"  [{score:.4f}] {text[:95]}...")
    print("=" * 60)

    del embed_model, reranker
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()