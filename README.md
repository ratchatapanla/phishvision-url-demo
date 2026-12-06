# PhishVision AI URL Demo

เดโม FastAPI สำหรับคัดกรองฟิชชิงจากข้อความ URL ด้วยโมเดล MLP ระบบคำนวณคุณลักษณะ 15 ค่าจาก URL และไม่เปิดเว็บไซต์ปลายทาง

## เปิดเดโม

ใช้ Python 3.12 และติดตั้งแพ็กเกจจากโฟลเดอร์ของรีโป

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\Start` phishvision.cmd
```

เปิด [http://127.0.0.1:8766](http://127.0.0.1:8766) แล้ววาง URL หรือชื่อโดเมนเพื่อทำนาย หน้าเว็บแสดงผลจากโมเดลที่อยู่ใน `url_demo_results_normalized/mlp.pt`

## ผลบนชุดทดสอบ

| จำนวน URL | Accuracy | Recall ฟิชชิง |
| ---: | ---: | ---: |
| 9,000 | 93.66% | 90.69% |

โมเดลเลือกค่า RMSprop ที่ learning rate 0.001 และ checkpoint ที่ epoch 15 จากชุด Validation ก่อนประเมินชุด Test ดูผลเต็มใน [mlp_metrics.json](url_demo_results_normalized/mlp_metrics.json) และประวัติการฝึกใน [mlp_history.csv](url_demo_results_normalized/mlp_history.csv)

## ฝึกซ้ำ

ดาวน์โหลด [Phishing and Legitimate Websites Dataset รุ่น 1.0](https://doi.org/10.5281/zenodo.21379702) จาก Zenodo แล้ววางไฟล์ ZIP ไว้ที่โฟลเดอร์รีโปด้วยชื่อ `dataset.zip` จากนั้นรัน

```powershell
.\.venv\Scripts\python.exe train_url_demo.py
```

ผลบนชุด Test นี้มาจากการแบ่งข้อมูลตามกลุ่มโดเมน คะแนนของ URL ที่ป้อนเองใช้คัดกรองเบื้องต้น ส่วนการประเมินกับข้อมูลใหม่ต้องมีป้ายกำกับจริง

## การทดลองข้ามชุดข้อมูล

รุ่นทดลองใช้ Zenodo ร่วมกับ ISCX-URL2016 และประเมินเพิ่มบน PhiUSIIL กับ PhishStorm
ดู [ตารางเปรียบเทียบ](url_demo_results_cross_source/comparison.csv) รุ่นที่เปิดด้วยไฟล์ CMD คือรุ่น Accuracy 93.66%

เพื่อทดลองซ้ำ ให้สร้างโฟลเดอร์ `validation_data` และวางไฟล์จากแหล่งต่อไปนี้

| ชื่อไฟล์ในเครื่อง | แหล่งข้อมูล |
| --- | --- |
| `benign.csv` และ `phishing.csv` | [ISCX-URL2016](https://www.unb.ca/cic/datasets/url-2016.html) ใช้สำเนา [Benign_list_big_final.csv และ phishing_dataset.csv](https://github.com/fcdalgic/GramBeddings/tree/main/data/ISCXURL2016) ตามลำดับ |
| `phiusiil.zip` | [PhiUSIIL จาก UCI](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset) |
| `storm-train.csv` และ `storm-test.csv` | [PhishStorm สำเนาจาก GramBeddings](https://github.com/fcdalgic/GramBeddings/tree/main/data/PhishStorm) ใช้ไฟล์ train.csv และ test.csv ตามลำดับ |

```powershell
.\.venv\Scripts\python.exe evaluate_cross_source.py
```

## การทดลองถ่วงสมดุลจากหลายแหล่ง

รุ่นทดลองฝึกจาก Zenodo, ISCX และ PhishStorm รวม 116,585 URL
โดยถ่วงสมดุลตามแหล่งข้อมูล คลาส และการมี path หรือ query
PhiUSIIL เป็นชุดทดสอบภายนอก โดยตัดกลุ่มโดเมนที่ซ้ำกับข้อมูลฝึกออก

อัตราเตือนผิดในกลุ่มเว็บปกติที่มี path หรือ query ลดเป็น 18.22% บน ISCX
และ 39.07% บน PhishStorm แต่ Recall บน Zenodo ลดจาก 90.69% เป็น 82.89%
เดโมจึงยังใช้โมเดลเดิมที่ Accuracy 93.66%

- [ตารางเปรียบเทียบและเกณฑ์ตัดสิน](url_demo_results_balanced/comparison.csv)
- [จำนวนตัวอย่างแยกตามแหล่งและ split](url_demo_results_balanced/split_counts.csv)
- [ผล Validation ราย epoch](url_demo_results_balanced/validation_history.csv)

รันจากข้อมูลต้นฉบับที่จัดวางตามหัวข้อก่อนหน้า

```powershell
.\.venv\Scripts\python.exe robust_url_experiment.py
```

หรือใช้ไฟล์คุณลักษณะและ split ที่อยู่ใน ZIP สำหรับส่งงาน

```powershell
.\.venv\Scripts\python.exe robust_url_experiment.py --splits prepared/balanced_splits.csv.gz
```
