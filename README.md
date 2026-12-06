# PhishVision AI URL Demo

เดโม FastAPI สำหรับคัดกรองฟิชชิงจากข้อความ URL ด้วยโมเดล MLP ระบบคำนวณคุณลักษณะ 15 ค่าจาก URL และไม่เปิดเว็บไซต์ปลายทาง

## เปิดเดโม

ใช้ Python 3.12 และติดตั้งแพ็กเกจจากโฟลเดอร์ของรีโป

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn url_demo:app --host 127.0.0.1 --port 8766
```

เปิด [http://127.0.0.1:8766](http://127.0.0.1:8766) แล้ววาง URL หรือชื่อโดเมนเพื่อทำนาย หน้าเว็บแสดงผลจากโมเดลที่อยู่ใน `url_demo_results/mlp.pt`

## ผลบนชุดทดสอบ

| จำนวน URL | Accuracy | Recall ฟิชชิง |
| ---: | ---: | ---: |
| 9,000 | 98.80% | 98.40% |

โมเดลเลือกค่า Adam ที่ learning rate 0.001 และ checkpoint ที่ epoch 17 จากชุด Validation ก่อนประเมินชุด Test ดูผลเต็มใน [mlp_metrics.json](url_demo_results/mlp_metrics.json) และประวัติการฝึกใน [mlp_history.csv](url_demo_results/mlp_history.csv)

## ฝึกซ้ำ

ดาวน์โหลด [Phishing and Legitimate Websites Dataset รุ่น 1.0](https://doi.org/10.5281/zenodo.21379702) จาก Zenodo แล้ววางไฟล์ ZIP ไว้ที่โฟลเดอร์รีโปด้วยชื่อ `dataset.zip` จากนั้นรัน

```powershell
.\.venv\Scripts\python.exe train_url_demo.py
```

ผลบนชุด Test นี้มาจากการแบ่งข้อมูลตามกลุ่มโดเมน คะแนนของ URL ที่ป้อนเองใช้คัดกรองเบื้องต้น ส่วนการประเมินกับข้อมูลใหม่ต้องมีป้ายกำกับจริง
