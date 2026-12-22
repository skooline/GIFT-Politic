# GIFT Political Benchmark — Revised Spatial PDE
## รายงานการจำลองสนามเมตริกและทดสอบ intrinsic curvature

วันที่ 22 ธันวาคม 2026 | ชุดข้อมูลและการแบ่ง train/validation/test เหมือนรุ่นก่อน

### 1. สิ่งที่แก้ไข

รุ่นเดิมให้ metric เป็นเมทริกซ์ g(t) ที่ค่าคงที่เชิงพื้นที่ ในพิกัดดังกล่าว Christoffel และ Riemann curvature เป็นศูนย์เสมอ จึงทดสอบได้เพียง metric adaptation ไม่ใช่ curvature โดยตรง รุ่นใหม่ให้ g(x1,x2,t) เป็นเมตริก Riemannian ขนาด 2x2 ที่ทั้ง g11, g12 และ g22 เปลี่ยนตามตำแหน่งและเวลาอย่างอิสระ (ภายใต้สมมาตรและ SPD) ไม่จำกัดเป็น conformal หรือ diagonal metric

สมการที่ใช้:
∂t g = L_V g - 2D* Ric(g) + κ T^(R) + 2D*(1-η) Q

V^k = D* g^{ij}(Γ^k_ij(g)-Γ^k_ij(g_ref)); g_ref=I ใน Cartesian chart.
คำนวณ Γ จาก first derivatives ของ g, Ric จาก ∂Γ และ ΓΓ,
และ Gaussian curvature K = ½ g^{ij} Ric_ij ใน 2D.
L_V g คำนวณจากทั้งอนุพันธ์ของ g และ V; ไม่ได้แทน Ric ด้วยเมทริกซ์สมมติ

Q=df⊗df+(Δ_g f-||df||_g²)g; f=-log m_coordinate + ½ log det g
เพราะความหนาแน่น ρ=dm/dV_g. อัปเดต coordinate belief measure แบบ discounted likelihood ที่เป็น Gaussian bump จากสัญญาณที่สังเกตได้ และคง m ไว้ระหว่างช่วง PDE. Normalization constant ไม่มีผลต่ออนุพันธ์ของ f. สัญญาณนี้เป็น proxy ไม่ใช่ข่าวลือหรือ credibility ที่วัดได้จริง

T_R เป็น covariance contrast ของอนุพันธ์ utility binary Gibbs ก่อนและหลัง feedback ณ metric เดิม โดย du คำนวณจากสนาม utility ที่ขึ้นกับ g(x) จริง. ใช้ taper ใกล้ขอบเขตเป็นสมมติฐาน spatial localization; T_R คงที่ตลอดช่วงเวลาระหว่างเหตุการณ์

เงื่อนไขที่กำหนดเพิ่มเติม: bounded coordinate patch [-5,5]^2, Dirichlet g=I ที่ขอบ, initial g=I, V เป็น DeTurck drift เทียบกับ metric อ้างอิงแบน. ไม่มีการเชื่อมข้ามขอบ. เป็นการแก้ทุกพจน์ใน GIFT PDE ที่ระบุภายใต้เงื่อนไขเหล่านี้ ไม่ใช่ทฤษฎีการมีอยู่ทั่วไปหรือการแก้บนแมนิโฟลด์ปิดทุกชนิด. ไม่อ้างว่า gauge-equivalent กับ forced PDE ที่มี V, m และ T อื่นหากไม่ได้แปลง fields เหล่านั้นพร้อมกัน

Finite difference ในอวกาศและ forward Euler ที่ปรับ step ตามเกณฑ์ความเสถียรและ SPD. หากหลุดช่วง numerical admissibility จะลด time step หรือแจ้ง failure ไม่ฉาย eigenvalues ลงช่วงและไม่เพิ่ม damping เทียมใน field equation. Initial metric และขอบถูกกำหนดล่วงหน้า. D*=0.12, interval=0.45, κ=6 gain, η=1-0.35 gain เป็นการเลือก calibration ทดลอง ไม่ใช่ค่าที่วัดจากมนุษย์. กริดหลัก 17x17; ตรวจ 25x25, 33x33 และลดเวลา step. พิกัดทั้งสองเป็น standardized economic stress และ public signal ไม่ใช่ระยะทางกายภาพ

### 2. การตรวจสอบสูตรเชิงตัวเลข

| กริด | RMSE conformal K | RMSE curved non-diagonal pullback | Flat non-diagonal pullback |
|---:|---:|---:|---:|
| 17x17 | 0.001045 | 0.001273 | 0 |
| 33x33 | 0.000237 | 0.000305 | 0 |
| 65x65 | 0.000057 | 0.000075 | 0 |

ตัวอย่างเชิงวิเคราะห์ g=e^{2u}I, u=0.15 cos(x)cos(y), K=2u e^{-2u}; อีกตัวอย่าง pullback โดย x'=x+0.2 sin(y), y'=y ให้ g12≠0. เมื่อ u=0 metric เปลี่ยนพิกัดแต่ K=0 ซึ่งแสดงว่า non-diagonal หรือ nonconstant metric ไม่จำเป็นต้องโค้ง. ตรวจ Q กับ f=(x²+y²)/2, flat stationary, forced non-diagonal field พร้อม K≠0, SPD, boundary, no-source nesting, ลำดับเวลาและ prefix test ผ่านทั้งหมด

### 3. การออกแบบการเปรียบเทียบ

ข้อมูล Cavari: 140 observations (ใช้ได้ 125), held-out 38 (เหตุการณ์ 9); Wooldridge/Gallup: 78 months (ใช้ได้ 75), held-out 23 (เหตุการณ์ 8). พยากรณ์ความเสี่ยงที่คะแนนความเห็นชอบในช่วงถัดไปจะลดลง ≥2 จุดเปอร์เซ็นต์. ตัวแปรเศรษฐกิจและ public signal ใช้จาก t-2 หรือนานกว่า คะแนนความเห็นชอบใช้ข้อมูลที่ t-1; ไม่ใช้ y_t ก่อน forecast. เฉพาะ train ใช้ fit scaler และ utility 5 coefficients; 25 candidate settings (rate,gain), validation log loss เท่านั้น. Test sequential update เมื่อ y ถูกเปิดเผย; ไม่มีการ fit test. ใช้โมเดลสาม baseline และ split เดิม. ความจุ latent state ไม่เท่ากันทั้งหมด แต่จำนวน fitted coefficients และ search budget เท่ากัน

### 4. ผลหลัก Held-out จริง

| แบบจำลอง | Cavari Log Loss | Cavari Brier | Wooldridge Log Loss | Wooldridge Brier |
|---|---:|---:|---:|---:|
| Bayesian | .607255 | .193458 | .703324 | .247953 |
| RL | **.597859** | **.189759** | **.637708** | **.223681** |
| GIFT Fixed | .600766 | .189903 | .647377 | .227506 |
| GIFT Evolving PDE | .600537 | .190333 | .652316 | .229545 |
| รุ่นเดิม g(t) homogeneous (ประกอบการวิเคราะห์) | .596093 | .190809 | .654717 | .230500 |

RL ชนะทั้ง Log Loss/Brier ในการเปรียบเทียบหลัก 4 แบบทั้งสองชุด. รุ่น PDE ดีกว่า Fixed เล็กน้อยใน Cavari และด้อยกว่าใน Wooldridge; ใน Wooldridge ดีกว่ารุ่น homogeneous เดิมเล็กน้อย แต่ Cavari ด้อยกว่า. การเปลี่ยน PDE และสูตร source ทำให้การเทียบกับ homogeneous ไม่สามารถแยกผลเฉพาะ curvature ได้. Simple references ยังสำคัญ: Cavari training prevalence .554638, Wooldridge frozen utility .625116 ต่างดีกว่า 4 โมเดลหลัก. Accuracy ที่ threshold 0.5 เท่ากันหมด 76.32%/65.22% แต่ recall=0, balanced accuracy=.5. Threshold ที่เลือกจาก validation ให้ PDE balanced accuracy 60.92%/49.17%, recall 66.67%/25%. จึงไม่ควรใช้ความแม่นยำดิบเป็นตัวตัดสิน

### 5. ได้ intrinsic curvature จริงหรือไม่?

| ตัววัด (ก่อน forecast ใน Test ยกเว้น g12/ช่วงค่า eigen ที่รวมทุกช่วง) | Cavari | Wooldridge |
|---|---:|---:|
| ค่าเฉลี่ย abs(local K) | 0.060751 | 0.162218 |
| Mean spatial RMS K (area weighted) | 0.026731 | 0.044062 |
| Max spatial abs(K) | 0.177298 | 0.210891 |
| Max abs(g12) | 0.072900 | 0.029653 |
| Min eigenvalue (accepted substeps) | 0.902384 | 0.957055 |
| Max eigenvalue (accepted substeps) | 1.354549 | 1.490138 |

ค่าที่ต่างจากศูนย์ของ K มาจากอนุพันธ์เชิงพื้นที่ของ metric จริง ไม่ใช่การกำหนด K ให้ไม่เป็นศูนย์หรือกราฟพื้นผิวสมมติ. ทั้งสองชุดเลือก rate=.15, gain=2; κ=12, η=.3. กราฟ g11, g12, g22 และ K จากสนามเดียวกันในผลลัพธ์. ทั้งหมด 625 และ 375 accepted time steps; ไม่มี rejection ใน selected primary runs. Metric เป็น SPD ตลอด selected runs.

### 6. Curvature โดยตรงมีอำนาจพยากรณ์หรือไม่?

เปรียบเทียบ readouts บนสนามเดียวกันและประวัติ feedback เดียวกัน:
p_metric = sigmoid(U(g_local)+gain A_t),
p_K = sigmoid(logit(p_metric)+b_K tanh(K_local/.1)),
p_volume = sigmoid(logit(p_metric)+b_V tanh(log sqrt(det g_local)/.1)).
b_K และ b_V fit บน Training เท่านั้น ใช้ L2=.03, 1 extra coefficient เท่ากัน. ทั้งสองเป็น secondary readouts ที่ไม่ป้อน feedback กลับสู่สนามและไม่ tune พารามิเตอร์ PDE ใหม่. K เป็น invariant เชิงเรขาคณิต แต่การ mapping ข้อมูลไปยังพิกัดและ local metric utility เป็น modeling choice; signed curvature predictor ไม่ได้ถูกบังคับโดยสมการสนาม

| Readout | Cavari Log Loss | Cavari Brier | Wooldridge Log Loss | Wooldridge Brier |
|---|---:|---:|---:|---:|
| PDE metric only | .600537 | .190333 | .652316 | .229545 |
| PDE + signed intrinsic K | .620576 | .194374 | .644703 | .226317 |
| PDE + local log volume (same capacity) | .617331 | .193398 | .644926 | .226410 |

Cavari: K ทำให้ log loss สูงขึ้น .020039 (ประมาณ 3.34%); b_K=-.434313.
Wooldridge: K ทำให้ log loss ลดลง .007612 (ประมาณ 1.17%); b_K=.141556.
แต่ K ดีกว่า local volume control เพียง .000223 ใน Wooldridge. 95% paired moving-block CI ของ K minus metric-only: Cavari [-.015224,.058576], Wooldridge [-.029695,.010269]; ทั้งคู่คร่อมศูนย์. K minus log-volume: Cavari [-.014086,.017791], Wooldridge [-.002954,.003669]. จึงยังไม่พบหลักฐานชัดเจนว่า K มี predictive value เฉพาะของมันเหนือ metric distortion. Bootstrap แบบ conditional block 4 observations, 4000 draws; ชุดเล็ก ไม่รวมความไม่แน่นอนจาก training/tuning. ไม่ใช่ causal proof

### 7. ปิดพจน์สมการสนามทีละพจน์ ณ hyperparameters เดิม

| Source | Cavari LL | Mean spatial RMS K | Wooldridge LL | Mean spatial RMS K |
|---|---:|---:|---:|---:|
| Full PDE (R+Q+Ricci–DeTurck) | .600537 | .026731 | .652316 | .044062 |
| No Ricci–DeTurck block (R+Q) | .600342 | .038441 | .654709 | .069712 |
| Reinforcement only | .600851 | .001808 | .646884 | .000901 |
| Information only | .600427 | .026745 | .652568 | .043803 |
| No sources | .600766 | 0 | .647377 | 0 |

การปิดทั้ง Ricci term และ DeTurck drift เป็น ablation ของกลุ่มพจน์ geometric flow; ไม่เท่ากับทำให้ K=0. Information tensor เป็นแหล่งหลักของ curvature ในกรณีทดลองนี้ ภายใต้ scale/likelihood ที่กำหนด แต่ curvature ที่มากขึ้นไม่ได้หมายถึง accuracy สูงขึ้น. PDE เริ่มจาก g=I; Q และ reinforcement มีศักยภาพสร้าง curvature แม้ปิด Ricci. No sources คง g=I และเป็น Fixed ที่ rate/gain เดียวกัน

### 8. Numerical resolution sensitivity

คง rate/gain, coefficients และ b_K ที่ fit จากกริดหลัก ไม่เลือกพารามิเตอร์ใหม่

| Grid | Maximum dt | Cavari PDE LL | Cavari +K LL | Wooldridge PDE LL | Wooldridge +K LL |
|---:|---:|---:|---:|---:|---:|
| 17 | .090 | .600537 | .620576 | .652316 | .644703 |
| 17 | .045 | .600535 | .620529 | .652314 | .644703 |
| 25 | .045 | .600464 | .621426 | .652447 | .644808 |
| 33 | .045 | .600523 | .622301 | .652443 | .644816 |

ค่าทำนายจาก metric-only มี MAE เทียบกริดหลัก .000245 และ .000252 ที่ 33x33, ขณะที่ mean abs(local K) เปลี่ยนจาก .060751 เป็น .070245 และ .162218 เป็น .186887 (ประมาณ 15–16%). ความโค้งเฉพาะจุดจึงยังมี discretization sensitivity; ไม่อ้าง convergence ของ empirical PDE solution อย่างเด็ดขาดจากสามกริด. อย่างไรก็ตามทิศทางของผลทำนาย +K vs metric-only ไม่สลับในกริดที่ทดสอบ

### 9. ข้อสรุปทางวิจัย

ผลนี้แยก 3 ประเด็น: (1) ตัวแก้ PDE สร้าง intrinsic curvature ได้จริงเชิงตัวเลข; (2) ภายใต้การ calibration นี้ curvature ไม่ให้ประโยชน์ด้าน prediction อย่างสม่ำเสมอ; (3) ความแม่นยำต่อ approval ไม่ใช่ welfare หรือ causal policy success. การนำ GIFT ไปทดสอบต่อควรใช้ข้อมูลตามเวลาและวัด interaction, reward และ report credibility โดยตรง; เปรียบเทียบกับ nonlinear adaptive-coefficient models ที่ capacity matched, ตรวจ mesh refinement, ขอบเขตและ gauge/reference sensitivity, และทดสอบกับข้อมูล prospective/รัฐอื่นที่เป็นอิสระ. ควรประเมิน utility ผ่าน geodesic readout หรือการวัด interaction manifold แยกจากการใช้ K โดยตรง เพื่อไม่สรุปจาก curvature link เพียงรูปเดียว

เลือกแบบจำลองเพื่อประโยชน์สังคมได้ต่อเมื่อวัด welfare และผลเชิงสาเหตุของนโยบายเพิ่มเติม ไม่ใช้ approval เพียงอย่างเดียว. ข้อมูลเป็น aggregate US historical approval สองชุดที่ทับซ้อนกันบางช่วง; release vintages และ original aggregation/smoothing ไม่ทราบครบ. ไม่ใช้ข้อมูลจริงรายบุคคล และไม่พิสูจน์ว่าปริภูมิปฏิสัมพันธ์ของมนุษย์มีความโค้งจากผล simulation เพียงอย่างเดียว

แหล่งข้อมูลและสมการ: Paper II และ Paper V ของ Chewin Pinmook; Cavari (2019) DOI 10.1111/psq.12594; Wooldridge approval documentation; Ricci-DeTurck formula Chow et al. Section 6.1 (12.10–12.11). URL, data provenance และวิธีรันใน README.md
