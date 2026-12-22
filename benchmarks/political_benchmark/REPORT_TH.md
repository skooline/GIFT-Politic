# รายงานทดสอบ GIFT สำหรับการพยากรณ์ความคิดเห็นทางการเมือง

**วันที่ทดสอบ: 22 ธันวาคม 2026** | ข้อมูลจริงย้อนหลังระดับสังคม | ไม่ใช่การทดลองเชิงสาเหตุ

## 1. คำถามการวิจัย

เรขาคณิตของปฏิสัมพันธ์ที่ปรับตามประสบการณ์และข้อมูลช่วยทำนายความเสี่ยงที่ความคิดเห็นทางการเมืองจะเปลี่ยนไปได้ดีกว่าแบบจำลองการเรียนรู้ Bayesian หรือ Reinforcement Learning หรือไม่?

กำหนดเหตุการณ์ y=1 เมื่อคะแนนความเห็นชอบต่อประธานาธิบดีลดลงอย่างน้อย 2 จุดเปอร์เซ็นต์ในข้อมูลครั้งถัดไป และ y=0 ในกรณีอื่น เกณฑ์นี้เลือกเพื่อเป็นนิยามเชิงปฏิบัติการ ไม่ใช่มาตรฐานทางรัฐศาสตร์หรือการเปลี่ยนพรรคของบุคคล ตัวชี้วัดไม่ใช่ความเป็นอยู่ที่ดีของสังคมโดยตรง

## 2. ข้อมูลและการแบ่งชุด

| ชุดข้อมูล | ดิบ | ใช้ได้ | Train | Validation | Test | เหตุการณ์ลดใน test |
|---|---:|---:|---:|---:|---:|---:|
| Cavari, 1981–2016 | 140 | 125 | 62 | 25 | 38 | 9 |
| Wooldridge/Gallup, 2001–2007 | 78 | 75 | 37 | 15 | 23 | 8 |

Cavari ใช้ลำดับ observation เนื่องจากไฟล์แพ็กเกจไม่มีวันที่รายไตรมาสที่ชัดเจน; ตัด 3 ตัวอย่างต้นของแต่ละฝ่ายบริหารเพราะต้องใช้ lag และไม่เชื่อมข้ามรัฐบาล ชุดทดสอบเริ่มที่ observation 100 ถึง 140 (เว้นช่วงเริ่มฝ่ายบริหารใหม่) ส่วน Wooldridge ใช้เดือนกันยายน 2005 ถึงกรกฎาคม 2007 เป็น test

ข้อมูล x ที่ใช้เหมือนกันสำหรับทั้งสี่แบบจำลอง:
- ประสบการณ์/ภาวะเศรษฐกิจ: unemployment และ consumer sentiment (Cavari) หรือราคาน้ำมันจริง (Wooldridge)
- สัญญาณสาธารณะ: ความสำคัญสัมพัทธ์ของปัญหาเศรษฐกิจเทียบต่างประเทศ (Cavari) หรือการเปลี่ยนแปลง log S&P500 (Wooldridge)
- ประวัติความคิดเห็น: คะแนนความเห็นชอบครั้งก่อนและการเปลี่ยนจากครั้งก่อนหน้า

ตัวแปรเศรษฐกิจและสัญญาณสาธารณะใช้ข้อมูลจาก t-2 หรือนานกว่าเมื่อเป้าหมายคือ t; คะแนนความเห็นชอบใช้ t-1 เป็นจุดเริ่มทำนาย สัญญาณข้อมูลเป็น proxy ไม่ใช่ความจริงของข่าวลือหรือความน่าเชื่อถือที่วัดได้โดยตรง ไม่ทราบ publication vintages และขั้นตอน smoothing ในต้นทางครบถ้วน จึงเป็น retrospective pseudo-out-of-sample ไม่ใช่ live forecast

## 3. แบบจำลองและการควบคุมความซับซ้อน

ทุกแบบใช้ utility พื้นฐานร่วมกัน มีสัมประสิทธิ์ 5 ตัว (intercept, ประวัติ 2 ตัว, พิกัดปฏิสัมพันธ์ 2 ตัว) fit ด้วย penalized logistic regression เฉพาะ Train โดย L2=0.03; standardization ใช้ Train เท่านั้น

ให้ x เป็นเวกเตอร์พิกัด 2 มิติ, h เป็นประวัติ approval, g เป็น SPD metric, z=(1,h,g^{-1}x/sqrt(1+x^T g^{-1}x)) และ U=w^T z + c A_t

- Bayesian Learning: ใช้ discounted Beta–Bernoulli posterior ของเหตุการณ์และ log-odds correction จาก prior prevalence พร้อม utility พื้นฐาน; เป็น Bayesian baseline แบบง่าย ไม่ใช่ Bayesian learning ที่เป็นไปได้ทั้งหมด
- Reinforcement Learning: contextual delta-rule / Rescorla–Wagner-style adaptation ของค่าพยากรณ์ (prediction error y-p) โดยไม่มีการวัด reward ของตัวบุคคล และไม่ใช่ Q-learning/MDP แบบเต็ม
- GIFT Fixed: g=I ตลอดเวลา; scalar correction A_t อัปเดตจาก prediction error
- GIFT Evolving: ใช้ correction แบบเดียวกับ Fixed แต่ปรับ SPD metric ด้วยทั้ง reinforcement และ information sources

GIFT Evolving ใช้ covariance contrast ตามแนว Paper II (beta=1):
T_R = Cov_after(dU_y) - Cov_before(dU_y)
= [p_after(1-p_after)-p_before(1-p_before)] a a^T โดย a=grad_x(w^T z) คำนวณที่ metric เดิมก่อนและหลัง feedback

Information tensor ตาม Paper V:
Q = df⊗df + (Delta_g f - ||df||_g^2)g,
f(x)=0.5||x-(0,mu)||^2 + constant
โดย mu เป็น discounted Gaussian report mean จากสัญญาณที่สังเกตได้ และคำนวณ J=Q_after-Q_before เพื่อบันทึกขนาดผลของข้อมูล

อัปเดต metric แบบ local source-only:
g_next = Projection_SPD[g+0.20*(-0.25(g-I)+c (T_R/(.025+||T_R||_F)+0.4 Q/(1+||Q||_F)))]
ขอบ eigenvalue [0.5,2]. อัตราส่วน 0.4 คงที่, อัตรา damping และ norm bounding เป็น numerical modeling choices ไม่ใช่พจน์ที่อ้างว่าพิสูจน์ได้จาก variational principle. นิยาม g เป็นค่าคงที่เชิงพื้นที่ ณ เวลาใดเวลาหนึ่ง จึงมี Ricci curvature เป็นศูนย์ โมเดลนี้ศึกษา **metric adaptation เท่านั้น ไม่ได้จำลอง intrinsic curvature หรือ PDE ฉบับเต็ม**. ข้อได้เปรียบถ้ามีไม่เท่ากับพิสูจน์ GIFT field equation.

ทุกแบบปรับ hyperparameters สองตัว (rate 5 ค่า, gain 5 ค่า = 25 candidates) ด้วย Validation Log Loss และ freeze coefficients และ hyperparameters ก่อนเริ่ม Test. อัปเดต state เมื่อผลจริงแต่ละช่วงเผยออกมาแล้ว (one-step prequential). ไม่ได้ fit test. GIFT Fixed/Evolving nested ที่ rate/gain เดียวกันเมื่อปิด R,Q. Bayesian, RL และ GIFT มีจำนวน latent states ต่างกัน จึงควบคุมจำนวนพารามิเตอร์ที่เรียนและ search budget ให้เท่ากัน แต่ไม่ได้อ้างว่าความจุเชิงฟังก์ชันเท่ากันทุกประการ

## 4. ผลหลัก (Test ไม่ร่วมการปรับ hyperparameters)

| Model | Cavari Log Loss | Cavari Brier | Wooldridge Log Loss | Wooldridge Brier |
|---|---:|---:|---:|---:|
| Bayesian Learning | 0.607255 | 0.193458 | 0.703324 | 0.247953 |
| Reinforcement Learning | 0.597859 | **0.189759** | **0.637708** | **0.223681** |
| GIFT Fixed Metric | 0.600766 | 0.189903 | 0.647377 | 0.227506 |
| GIFT Evolving Metric | **0.596093** | 0.190809 | 0.654717 | 0.230500 |
| Training prevalence reference | 0.554638 | 0.183608 | 0.701740 | 0.254295 |
| Frozen common utility reference | 0.623295 | 0.189126 | 0.625116 | 0.218626 |

Log Loss และ Brier ยิ่งต่ำยิ่งดี. ในการเปรียบเทียบสี่แบบ Evolving ชนะ Log Loss ใน Cavari แต่ RL ชนะ Brier และชนะทั้งสอง metric ใน Wooldridge. อย่างไรก็ตาม baseline ง่ายกว่าชนะทุกแบบใน Cavari (prevalence) และ Wooldridge (frozen utility). จึงยังไม่มีหลักฐานว่าโมเดลซับซ้อนเพิ่มคุณค่าพยากรณ์เหนือ reference ทั้งสองอย่างสม่ำเสมอ

Accuracy ที่ cut-off 0.5: ทุกแบบ 76.32% (29/38) ใน Cavari, 65.22% (15/23) ใน Wooldridge. Balanced Accuracy = 50%, recall เหตุการณ์ลด = 0% ทั้งหมด เพราะทำนายว่าไม่ลดทุกตัวอย่าง. ไม่ใช่ความสามารถในการจับการเปลี่ยนพฤติกรรม

### การคัดกรองเหตุการณ์: การวิเคราะห์รอง (เลือก threshold จาก validation เท่านั้น)

| Model | Cavari threshold | Acc | Balanced Acc | Recall | Wooldridge threshold | Acc | Balanced Acc | Recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Bayesian | .20 | 57.89% | 60.92% | 66.67% | .20 | 43.48% | 47.92% | 62.50% |
| RL | .15 | 57.89% | 60.92% | 66.67% | .35 | 65.22% | 52.92% | 12.50% |
| GIFT Fixed | .15 | 57.89% | 60.92% | 66.67% | .35 | 60.87% | 46.67% | 0% |
| GIFT Evolving | .50 | 76.32% | 50.00% | 0% | .30 | 69.57% | 59.17% | 25.00% |

การวิเคราะห์รองนี้เพิ่มเติมหลังตรวจพบปัญหาที่ cut-off 0.5 แต่ค่าจุดตัดเลือกด้วย Validation เท่านั้น ไม่เลือกจาก Test; ไม่ถือเป็นผลยืนยันแบบ pre-registered

### ความไม่แน่นอนและ ablation

Evolving - Fixed Log Loss: Cavari -0.004673, 95% paired moving-block interval [-0.031439, 0.026436]; Wooldridge +0.007340 [-0.005138, 0.026988].
Evolving - RL: Cavari -0.001766 [-0.026947,0.028565]; Wooldridge +0.017009 [0.010678,0.027164].
Bootstrap แบบ paired 4 observations, 4,000 draws เคารพขอบเขต administration; เป็น exploratory conditional intervals บนชุดเล็กและไม่รวมความไม่แน่นอนของการฝึก/เลือกโมเดล ไม่ควรตีความเป็นการทดสอบนัยสำคัญขั้นเด็ดขาด

| Sources (locked Evolving hyperparameters) | Cavari log loss | Wooldridge log loss |
|---|---:|---:|
| R + Q | 0.596093 | 0.654717 |
| R only | 0.598283 | 0.646910 |
| Q only | 0.596238 | 0.654738 |
| Neither | 0.600766 | 0.647377 |

Q ช่วยลด Log Loss เล็กน้อยใน Cavari แต่เพิ่ม Log Loss ใน Wooldridge; ไม่สามารถอนุมานผลเชิงสาเหตุของข่าวสารหรือ reinforcement ได้จาก proxy นี้

### Sensitivity ต่อคำนิยามเหตุการณ์ (สำรวจเพิ่มเติม)

| Decline threshold | Cavari winner among four (log loss) | Wooldridge winner among four (log loss) |
|---|---|---|
| 1 จุดเปอร์เซ็นต์ | Bayesian | RL |
| 2 จุดเปอร์เซ็นต์ | Evolving GIFT | RL |
| 3 จุดเปอร์เซ็นต์ | Evolving GIFT | Evolving GIFT |

ทุกเกณฑ์รันด้วย protocol เดิมและ tune เฉพาะ validation; ไม่เปลี่ยนข้อสรุปหลักตามผลที่เลือกภายหลัง. ผลแสดงความไวต่อคำจำกัดความ target

## 5. ข้อสรุปและนโยบายเพื่อสังคม

ไม่มีผู้ชนะสากล. หากเลือก baseline ที่แข็งแรงและง่ายต่อการอธิบายเพื่อศึกษาต่อ ให้ใช้ RL เป็นหนึ่งในคู่เปรียบเทียบหลัก (Brier ดีที่สุดทั้งสองชุดในสี่แบบหลัก) ควบคู่กับ reference ง่าย ๆ. GIFT Evolving มีสัญญาณว่าการเปลี่ยน metric อาจช่วยบางบริบท แต่ไม่ได้ชนะอย่างยั่งยืน และไม่สามารถจับเหตุการณ์ลดลงได้ดีพอที่จะนำไปใช้โดยตรง. Bayesian เป็นคู่แข่งสำคัญสำหรับความไม่แน่นอน โดยเฉพาะเมื่อคำนิยามเหตุการณ์เปลี่ยน

การนำไปช่วยนโยบายสาธารณะควรใช้ความเสี่ยงที่พยากรณ์ได้เป็นสัญญาณให้ศึกษาความต้องการของสังคมเพิ่มเติม ไม่ใช่เครื่องมือเพิ่มความนิยมให้ฝ่ายใด. เป้าหมาย welfare ต้องวัดจากการลดความยากจน ภาระค่าครองชีพ การเข้าถึงบริการ ความปลอดภัย ความเป็นธรรม และผลกระทบต่อกลุ่มเปราะบาง แยกออกจากคะแนน approval

ขั้นต่อไป: ข้อมูลไทยที่บันทึกตามเวลา มีวันที่เผยแพร่และการวัดเหตุการณ์ก่อน/หลังที่แยกชัดเจน; ผลสำรวจ panel หรือ roll-call สำหรับพฤติกรรมจริง; วัด reward และการรับรู้ข้อมูลโดยตรง; pre-register protocol, ขยาย nested walk-forward และ out-of-country validation; เทียบ hierarchical Bayesian/dynamic GLM, contextual RL ที่ยืดหยุ่น, และ non-geometric adaptive coefficient model ที่ capacity-match กับ GIFT. ทดสอบผลของนโยบายด้วย randomized/quasi-experimental design (ถ้าเป็นไปได้อย่างมีจริยธรรม), ประเมิน welfare, cost, uncertainty และ fairness โดยไม่ใช้ข้อมูลส่วนบุคคลเพื่อชี้นำทางการเมือง

แหล่งข้อมูล: Cavari (2019) DOI https://doi.org/10.1111/psq.12594; R package tseffects approval documentation https://cran.r-project.org/web/packages/tseffects/refman/tseffects.html; Wooldridge approval documentation https://vincentarelbundock.github.io/Rdatasets/doc/wooldridge/approval.html. รายละเอียด data provenance และวิธีรันใน README.md
