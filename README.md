# PhishVision AI URL Demo

เดโม FastAPI สำหรับคัดกรองเว็บไซต์ฟิชชิงจากข้อความ URL ด้วย MLP หรือจากภาพหน้าจอด้วย ResNet18 ทั้งสองโหมดให้ผลทำนายแยกกัน และระบบไม่เปิดเว็บไซต์ปลายทาง

## เปิดเดโม

ใช้ Python 3.12 และติดตั้งแพ็กเกจจากโฟลเดอร์ของรีโป

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
& ".\Start phishvision.cmd"
```

เปิด [http://127.0.0.1:8766](http://127.0.0.1:8766) แล้วเลือก **วิเคราะห์ URL** หรือ **วิเคราะห์ภาพหน้าจอ** โหมดภาพรองรับ PNG, JPEG และ WebP ขนาดไม่เกิน 8 MB เปิดเดโมด้วย checkpoint ที่อยู่ในรีโปได้โดยตรง ปิดหน้าต่าง CMD ที่รันเซิร์ฟเวอร์หรือกด Ctrl+C เพื่อหยุดเดโม

## โครงสร้างโค้ด

| ไฟล์หรือโฟลเดอร์ | หน้าที่ |
| --- | --- |
| `Start phishvision.cmd` | เปิดเซิร์ฟเวอร์เดโมบน Windows |
| `url_demo.py` | ตั้งค่า FastAPI รับข้อมูลและคืนผลผ่าน API |
| `web/` | หน้าเดโม HTML, CSS และ JavaScript |
| `inference.py` | โหลด checkpoint และทำนายจาก URL หรือภาพ |
| `models.py` | สถาปัตยกรรม MLP, CNN, ResNet18 และการเตรียมภาพที่ใช้ร่วมกัน |
| `url_features.py` | คำนวณคุณลักษณะ 15 ค่าจากข้อความ URL |
| `prepare.py` และ `train.py` | เตรียมข้อมูล แบ่งตามกลุ่มโดเมน และฝึกโมเดลในรายงาน |
| `train_url_demo.py` | ฝึก MLP ที่ใช้ข้อความ URL รุ่นอ้างอิง |
| `evaluate_cross_source.py` และ `robust_url_experiment.py` | ทดลองและประเมินโมเดล URL ข้ามชุดข้อมูล |

## ผลบนชุดทดสอบ

| โหมด | จำนวนตัวอย่าง | Accuracy | Recall ฟิชชิง | F1 ฟิชชิง |
| --- | ---: | ---: | ---: | ---: |
| URL ด้วย MLP | 9,000 URL | 88.61% | 82.89% | 88.47% |
| ภาพหน้าจอด้วย ResNet18 | 820 ภาพ | 84.15% | 68.18% | 40.91% |

เดโมใช้ MLP ถ่วงสมดุลที่เลือก checkpoint epoch 17 จาก Validation ด้วยเป้า Recall เฉลี่ย 90% และใช้ threshold 0.5534 ชุด Test หลักมี 9,000 URL ดู [ตัวเลขหน้าเดโม](url_demo_results_balanced/mlp_metrics.json) และ [ผลของรุ่นเดิม](url_demo_results_normalized/mlp_metrics.json) สำหรับเทียบ

โหมดภาพใช้ [checkpoint ResNet18](results/resnet18.pt) และ [ผล Test 820 ภาพ](results/resnet18_metrics.json) ส่วนโมเดล URL ใช้ [checkpoint MLP](url_demo_results_balanced/mlp.pt) ทั้งสองโมเดลใช้ชุดทดสอบต่างกัน

## ฝึกโมเดล URL รุ่นเดิมซ้ำ

ดาวน์โหลด [Phishing and Legitimate Websites Dataset รุ่น 1.0](https://doi.org/10.5281/zenodo.21379702) จาก Zenodo แล้ววางไฟล์ ZIP ไว้ที่โฟลเดอร์รีโปด้วยชื่อ `dataset.zip` จากนั้นรัน

```powershell
.\.venv\Scripts\python.exe train_url_demo.py
```

ผลบนชุด Test นี้มาจากการแบ่งข้อมูลตามกลุ่มโดเมน คะแนนของ URL ที่ป้อนเองใช้คัดกรองเบื้องต้น ส่วนการประเมินกับข้อมูลใหม่ต้องมีป้ายกำกับจริง

## การทดลองข้ามชุดข้อมูล

รุ่นทดลองใช้ Zenodo ร่วมกับ ISCX-URL2016 และประเมินเพิ่มบน PhiUSIIL กับ PhishStorm
ดู [ตารางเปรียบเทียบการทดลองรอบก่อน](url_demo_results_cross_source/comparison.csv)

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
เดโมฉบับส่งงานใช้รุ่นถ่วงสมดุลเพื่อสาธิตผลการลดการแจ้งเตือนผิดข้ามแหล่งข้อมูล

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
