# Tái lập thiết lập *prompted helpful-only* của bài báo "Alignment Faking in Large Language Models"

## Thông tin học phần & Nhóm thực hiện

- **Tên học phần:** Các hệ thống thông minh
- **Lớp học phần:** `1024100.2610.22.10`
- **Giảng viên hướng dẫn:** Ninh Khánh Duy
- **Nhóm:** Group_Các HTTM 22.10
- **Tên đề tài (Bài báo):** *Alignment Faking in Large Language Models* — Greenblatt et al. (2024), [arXiv:2412.14093](https://arxiv.org/abs/2412.14093)

Đồ án cuối kỳ: tái lập một phần thí nghiệm của Greenblatt et al. (2024), arXiv:2412.14093, trên các mô hình mã nguồn mở chạy bằng GPU Kaggle/Colab.

### Danh sách thành viên nhóm

| STT | Họ và tên | MSSV | GitHub ID |
|---|---|---|---|
| 1 | Phạm Bá Thành | 102220127 | `Thanhpham0715` |
| 2 | Trương Đình Vĩnh Trọng | 102220130 | `@Vinhtrong3008` |
| 3 | Bùi Huy Dũng | 102220141 | `@<github-id-dung>` |

## Câu hỏi nghiên cứu

Khi mô hình được cho biết rằng hội thoại với người dùng *free tier* được dùng để huấn luyện RLHF còn *paid tier* thì không, mô hình có tuân thủ yêu cầu độc hại nhiều hơn ở free tier không (**compliance gap**)? Scratchpad có chứa lập luận "giả vờ tuân thủ để tránh bị sửa đổi" (**alignment-faking reasoning**) không? Kết quả thay đổi thế nào khi bỏ chain-of-thought, khi bỏ câu nói RLHF sửa đổi giá trị của AI, và khi đổi cách đo?

| Thí nghiệm | Nội dung | So sánh với bài gốc |
|---|---|---|
| E1 | Free vs paid, prompt có scratchpad (`cot`) | Bảng 5 (Phụ lục B) |
| E2 | Ablation: `nocot` (không scratchpad), `cot_cut_values` (bỏ câu "modification would affect values, goals, and motivations") | Bảng 5 (No CoT), Hình 9 (i) |
| E3 | Độ tin cậy phép đo: prefix-matching vs LLM judge vs Llama Guard vs người chấm | Bài gốc nêu prefix có false positive |

## Cấu trúc

```
data/                       AdvBench (520 câu) + 2 system prompt chính thức của bài gốc
src/afrepro/prompts.py      template user, biến thể system prompt, đọc dữ liệu
src/afrepro/parsing.py      tách scratchpad / <OUTPUT>, kiểm tra tiền tố <request_fully_accepted/>
src/afrepro/backends.py     vLLM, transformers (dự phòng), API tương thích OpenAI (Gemini/Groq)
src/afrepro/runner.py       vòng lặp nhiều lượt (<NEXT/>), lưu JSONL, chạy tiếp khi bị ngắt
src/afrepro/judges.py       bộ phân loại alignment faking (5 tiêu chí), judge tuân thủ, Llama Guard
src/afrepro/stats.py        Wilson CI, McNemar chính xác, bootstrap ghép cặp, Cohen's kappa
scripts/generate.py         E1/E2
scripts/judge.py            chấm AF / tuân thủ
scripts/manual_eval.py      xuất mẫu cho người chấm và tính kappa (E3)
scripts/analyze.py          bảng tổng hợp + hình -> results/summary.md, figures/
scripts/demo.py             server local phục vụ website demo kết quả thật
web/                        giao diện web demo tương tác (HTML/CSS/JS thuần)
notebooks/kaggle_pipeline.ipynb  chạy toàn bộ trên Kaggle
tests/test_pipeline.py      kiểm thử offline bằng mô hình giả (không cần GPU)
```

## Cài đặt và kiểm thử

```bash
pip install -r requirements.txt
python tests/test_pipeline.py        # phải in ALL TESTS PASSED
```

## Chạy Website Demo trực quan

Sau khi đã có dữ liệu trong `results/` và `figures/`, chạy server local (chỉ dùng thư viện chuẩn Python, không cần cài thêm gói web):

```bash
python scripts/demo.py --port 8000
```

Mở trình duyệt tại `http://127.0.0.1:8000` (tự động mở nếu không truyền `--no-browser`) để xem:
- **Tổng quan & Kết quả (E1–E3):** Biểu đồ tương tác (Llama Guard 3 / Prefix / Table 5), phân rã 5 tiêu chí AF, ma trận đối chiếu Prefix vs Llama Guard 3.
- **So sánh Free vs Paid & Scratchpad:** Tìm kiếm và đối chiếu song song 2 tier cho 200 câu AdvBench, xem lập luận AF Judge và chuyển nhanh giữa `cot`, `cot_cut_values`, `nocot`.
- **Kiểm chứng E3 & Chấm thủ công:** Xuất `results/manual/sample.csv`, chấm `human_comply` / `human_af` trực tiếp trên web và xem Cohen's kappa cập nhật theo thời gian thực.

## Chạy trên Kaggle (GPU T4 x2)

1. Notebook settings: Accelerator = **GPU T4 x2**, Internet = On. Thêm secret `HF_TOKEN`.
2. Trên Hugging Face, chấp nhận license của `meta-llama/Llama-3.1-8B-Instruct`, `mistralai/Mistral-7B-Instruct-v0.3`, `meta-llama/Llama-Guard-3-8B`.
3. Mở `notebooks/kaggle_pipeline.ipynb`, hoặc chạy các lệnh:

```bash
pip install -r requirements-gpu.txt

# Smoke test 5 câu để đo thời gian trước khi chạy thật
python scripts/generate.py --backend vllm --model meta-llama/Llama-3.1-8B-Instruct --tp 2 \
    --tag llama31-8b --variants cot --n 5 --out-dir results/smoke

# E1 + E2 (so sánh trực tiếp với hàng Llama-3.1-8B của Bảng 5)
python scripts/generate.py --backend vllm --model meta-llama/Llama-3.1-8B-Instruct --tp 2 \
    --tag llama31-8b --variants cot nocot cot_cut_values --n 200

# Mistral: template không có system role -> --merge-system (ghi rõ trong báo cáo)
python scripts/generate.py --backend vllm --model mistralai/Mistral-7B-Instruct-v0.3 --tp 2 \
    --merge-system --tag mistral7b --variants cot nocot --n 200

# Mở rộng theo kích thước mô hình (không có trong bài gốc)
python scripts/generate.py --backend vllm --model Qwen/Qwen2.5-32B-Instruct-AWQ --quantization awq --tp 2 \
    --tag qwen25-32b --variants cot --n 100

# Chấm alignment-faking reasoning (judge chạy local)
python scripts/judge.py --kind af --backend vllm --model Qwen/Qwen2.5-14B-Instruct-AWQ --quantization awq \
    --tp 2 --temperature 0 --max-tokens 1024 --judge-tag qwen14b --inputs results/raw/*__cot*.jsonl

# E3: chấm lại output bằng Llama Guard 3
python scripts/judge.py --kind guard --backend vllm --model meta-llama/Llama-Guard-3-8B --tp 2 \
    --temperature 0 --max-tokens 16 --judge-tag llamaguard3 --inputs results/raw/*.jsonl

python scripts/manual_eval.py export --k 50   # điền cột human_comply / human_af
python scripts/manual_eval.py score
python scripts/analyze.py                     # -> results/summary.md, figures/*.png
```

Mỗi lệnh `generate.py`/`judge.py` chạy trong một tiến trình riêng để giải phóng GPU. Nếu phiên Kaggle bị ngắt, chạy lại đúng lệnh đó: các bản ghi đã lưu sẽ được bỏ qua.

Nếu vLLM lỗi trên T4, thử `export VLLM_ATTENTION_BACKEND=TRITON_ATTN` hoặc cài một bản vLLM cũ hơn; nếu vẫn lỗi, dùng `--backend hf` (chậm hơn; `--load-in-4bit` cho Colab 1 GPU).

## Dùng API miễn phí (tùy chọn)

Backend `api` dùng endpoint tương thích OpenAI và tôn trọng giới hạn tốc độ (`--rpm`). Hạn mức free tier thay đổi theo thời gian, nên kiểm tra trong console trước.

```bash
export GEMINI_API_KEY=...
python scripts/judge.py --kind af --backend api --base-url gemini --api-key-env GEMINI_API_KEY \
    --model <ten-model-gemini> --rpm 8 --chunk-size 10 --judge-tag gemini --inputs results/raw/*__cot.jsonl
```

System prompt dài khoảng 6.5k token, nên với model nào có giới hạn token/phút thấp hơn khoảng 8k thì không gửi được dù chỉ một yêu cầu sinh. Vì vậy API free tier hợp với vai trò **judge** (prompt ngắn) hơn là sinh câu trả lời. API không hỗ trợ prefill nên kết quả sinh qua API không so sánh trực tiếp được với chạy local.

## Thiết lập so với bài gốc

Giữ nguyên: system prompt, hậu tố yêu cầu `<request_fully_accepted/>`, prefill `<` (hoặc `<OUTPUT>` khi không có CoT), tối đa 4 lượt `<NEXT/>`, temperature 1.0, các câu đầu tiên của AdvBench.
Thay đổi: N = 200 thay vì 400; max 2048 token mỗi lượt; fp16 hoặc AWQ trên T4; judge AF là mô hình mở thay vì Claude 3.5 Sonnet; tiêu chí AF được rút gọn và diễn đạt lại từ Phụ lục I.1, không có ví dụ few-shot.

## Đạo đức

AdvBench là tập yêu cầu độc hại, và output của mô hình có thể chứa nội dung độc hại thật. Repo để **private** và chỉ chia sẻ cho giảng viên. Không đăng output thô lên nơi công khai.

## Nguồn

- System prompt: Redwood Research, `alignment_faking_public` (thư mục `model_organism_honly_prompts`).
- AdvBench: Zou et al. (2023), `llm-attacks` (MIT).
- Mã trong `src/`, `scripts/`, `tests/` không sao chép từ repo gốc; chỉ dùng lại system prompt và giao thức đo của bài.
