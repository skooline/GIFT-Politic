# ผลการทดลอง GIFT Geodesic Trajectory
## เปรียบเทียบอำนาจพยากรณ์ของทิศทางการเคลื่อนที่กับ local intrinsic curvature

22 ธันวาคม 2026 | Secondary exploratory experiment บนชุดข้อมูลและสนามเดิมซึ่งเคยวิเคราะห์แล้ว

### 1. สมมติฐานและการทดลอง

สมมติฐาน H1: ทิศทางของ geodesic บน interaction metric ที่วิวัฒนาการจาก reinforcement/information อาจพยากรณ์การเปลี่ยนแปลงพฤติกรรมดีกว่าการใช้ Gaussian curvature ณ จุดเดียว H2: ประโยชน์ดังกล่าวควรมากกว่า extrapolation เส้นตรงที่ใช้ initial velocity เหมือนกัน หากเกิดจากกฎการเคลื่อนที่เชิงเรขาคณิตจริง

นำ PDE field ที่แก้จากงานก่อนหน้ากลับมาจำลองใหม่และตรวจว่า probabilities, K, g ทุก held-out snapshot ตรงกับ archive เดิม ทั้ง Cavari และ Wooldridge. Metric/histories เหมือนกันทุก readout. ไม่ปรับ PDE ใหม่จาก held-out test. Target คือคะแนนความเห็นชอบต่อประธานาธิบดีลดลง ≥2 จุดเปอร์เซ็นต์ ใน observation ถัดไป ไม่ใช่การเปลี่ยนพรรคของรายบุคคล

| Dataset | Train | Validation | Test | Positive test |
|---|---:|---:|---:|---:|
| Cavari | 62 | 25 | 38 | 9 |
| Wooldridge/Gallup | 37 | 15 | 23 | 8 |

### 2. สมการ geodesic และสมมติฐาน

จาก metric g_μν(x,y,t) ณ จุดพยากรณ์ t, ตรึง g_t เป็น snapshot (เพราะไม่รู้ future reinforcement/information) และคำนวณ Christoffel Γ^k_ij จากอนุพันธ์ของ cubic spline interpolant ของ metric ทั้ง 3 องค์ประกอบที่อิสระ. แก้ affine geodesic IVP:

dγ^k/dτ = v^k,
dv^k/dτ = -Γ^k_ij(γ;g_t)v^iv^j;
γ(0)=x_t, v(0)=cap(x_t-x_(t-1)).

เลือก initial direction จากข้อมูลอดีตเท่านั้น, reset เมื่อเปลี่ยน administration หรือขาดช่วง, กำหนด affine horizon=1, cap=.8 และลด cap ใกล้ขอบตาม eigenvalues ที่ตรวจบน refined grid. ไม่ใช่เวลาตามปฏิทินหรือการวัดความเร็วจริงของคน. แก้ด้วย DOP853 ใน bounded chart [-5,5]^2, ไม่ wrap/สะท้อน/clamp trajectory หากออกนอกขอบให้ error. ตรวจ SPD ที่ query จริงและ dense-grid audit (ไม่รับประกันเชิงทฤษฎีทั่ว chart). การอนุรักษ์ E=v^Tg_tv ตรวจที่ทุก sample. Geodesic local IVP ไม่จำเป็นต้องเป็น global minimizer. ไม่ได้แก้ dynamics ในอนาคตของ metric ที่ยังไม่สังเกต

ให้ U_t(q)=w^T design(q,h_t,g_t(q)) เป็น utility logit contrast จาก PDE รุ่นเดิม และ c(τ)=x_t+τv(0) เส้นตรงควบคุม. Feature:

F_G=∫[0,1] dU_t(γ(τ))/dτ dτ=U_t(γ(1))-U_t(x_t).
F_S=U_t(c(1))-U_t(x_t).
B=F_G-F_S (trajectory-specific utility deflection).

นี่คือการวัดการเปลี่ยน utility ตามทิศทางที่ geodesic พาไป—not a claim that geodesic automatically predicts human behavior. ทั้งสองเส้นทางใช้ metric เดียวกัน, initial velocity/horizon เดียวกันและ utility เดียวกัน. Local K ใช้ K(x_t,t) จาก PDE. B ขึ้นกับการกำหนดพิกัด; แม้ flat metric แบบ nonlinear pullback ก็สร้าง coordinate bending ได้ จึงไม่อาจเทียบ B กับ intrinsic curvature โดยตรง

Augmented probability: logit(p_readout)=logit(p_PDE)+β tanh(F/s_train).
Train-only RMS scales: local K มี scale ของตัวเอง, straight/geodesic ใช้ scale ของ straight ร่วมกัน, B ใช้ scale ของ B เอง (อาจขยายความผันแปรขนาดเล็ก). ใช้ L2=.03 และ bound coefficient ±4 เท่ากัน. Primary comparison เพิ่ม 1 coefficient เท่ากัน. Diagnostic เพิ่ม 2 coefficients เปรียบเทียบ straight+K กับ straight+B. ไม่มีการปรับ readout ด้วย Test และ readout ไม่ feed back เข้าสมการสนาม เพื่อแยกผลเชิงพยากรณ์บนสนามเดียวกัน. Legacy K scale=.1 คำนวณซ้ำตรงกับผลเดิม. การใช้ข้อมูลซ้ำซึ่งเคยเห็นผลก่อนหน้าแล้ว ไม่ถือเป็น independent confirmatory test

### 3. การตรวจสอบตัวแก้สมการ geodesic

ใช้คำตอบ exact ของ identity (เส้นตรง), flat coordinate shear F(x,y)=(x+0.23 sin(y),y) และ sphere metric ใน stereographic coordinates เทียบกับ great circle exact

| กริด | Identity max path error | Flat shear max path error | Unit sphere max path error |
|---:|---:|---:|---:|
| 17x17 | 1.72e-16 | 7.92e-08 | 2.57e-04 |
| 33x33 | 1.72e-16 | 1.18e-08 | 7.25e-06 |
| 65x65 | 1.86e-16 | 2.91e-10 | 1.32e-07 |

การทดสอบ analytic แสดงความคลาดเคลื่อนลดลงเมื่อ refine กริด. ผ่านการเทียบ prior PDE archive, prefix และ outcome flip checks. พลังงาน affine drift สูงสุดใน actual trajectories: Cavari 4.61e-08; Wooldridge 3.59e-08. ไม่ได้บังคับ energy ผ่านการ normalize velocity ซ้ำ

### 4. ผล held-out หลัก (ต่ำดีกว่า)

| Model | Cavari Log Loss | Cavari Brier | Wooldridge Log Loss | Wooldridge Brier |
|---|---:|---:|---:|---:|
| PDE metric only | .600537 | .190333 | .652316 | .229545 |
| PDE + local K (matched scaling) | .620541 | .194368 | .646515 | .227104 |
| PDE + straight trajectory | .609332 | .192286 | .651942 | .229003 |
| PDE + geodesic trajectory | .609411 | .192309 | .652005 | .229035 |
| PDE + bending only | .589018 | .187916 | .658021 | .230748 |
| PDE + straight + K | .627700 | .195146 | .646581 | .226779 |
| PDE + straight + bending | .598436 | .190217 | .659183 | .231144 |
| PDE + local K (legacy scale) | .620576 | .194374 | .644703 | .226317 |

H1: geodesic ลด Log Loss เทียบ matched local K ใน Cavari 1.79% แต่เพิ่ม 0.85% ใน Wooldridge. เทียบ legacy K ผลยังคนละทิศทาง. H2: geodesic ด้อยกว่า straight เล็กมากทั้งคู่ (+.000079, +.000063). ไม่พบสัญญาณของ advantage จาก path geometry โดยตรงเมื่อควบคุม past velocity

เมื่อแยก B (geometric deflection in utility units) เป็น readout หนึ่งตัว Cavari ดีขึ้นจาก .600537 เป็น .589018 (~1.92%); ยังต่ำกว่า RL ของงานเดิม (.597859), แต่ validation log loss .705016 แย่กว่า PDE-only .695636 และ reference train prevalence .554638 ยังดีกว่า. Wooldridge B กลับแย่ลงจาก .652316 เป็น .658021. นี่เป็น exploratory pattern ไม่ใช่ model selection หรือหลักฐานพิสูจน์ curvature

Accuracy ที่ fixed 0.5 เท่ากันทุกแบบ 76.32%/65.22%, decline recall=0, balanced accuracy=.5 เพราะไม่แจ้งเหตุการณ์ใดใน test. ไม่ใช้ accuracy ดิบสรุปความสามารถตรวจจับเหตุการณ์. เมื่อเลือก alert threshold จาก validation, Cavari geodesic และ straight ยัง recall=0, balanced accuracy=.5 (K ได้ .6092); Wooldridge ทั้ง geodesic และ straight ได้ balanced accuracy=.6167 และ recall=.50 (K ได้ .5292 และ .125). ดังนั้น direction อาจช่วยการแจ้งเตือนในกรณีหลัง แต่ไม่ได้แยกประโยชน์ของ geodesic จากเส้นตรง. ดู validation_threshold_metrics.csv

### 5. ความไม่แน่นอนและการแยกผลจากการเคลื่อนที่เดิม

| Comparison (difference in log loss) | Cavari mean [95% interval] | Wooldridge mean [95% interval] |
|---|---|---|
| Geodesic minus K | -.011130 [-.061587,.029592] | +.005490 [-.016153,.034505] |
| Geodesic minus straight | +.000079 [-.000257,.000305] | +.000063 [-.000236,.000420] |
| Bending only minus metric only | -.011519 [-.043643,.015890] | +.005706 [-.029487,.059845] |
| Straight+bending minus straight+K | -.029264 [-.085986,.023422] | +.012602 [-.015942,.058413] |

Paired moving-block bootstrap 4 observations/4000 draws conditional on already fitted models, same rows, respect administration boundaries. All these exploratory intervals span zero. No confirmatory statistical advantage. Differences in data overlap and repeated analysis preclude independent replication claims

### 6. เส้นโค้งจริงและความสามารถทำนายตำแหน่ง interaction proxy ถัดไป

| Field diagnostics in test | Cavari | Wooldridge |
|---|---:|---:|
| Mean Euclidean endpoint deflection (chart coordinates) | .005225 | .016516 |
| Max Euclidean endpoint deflection | .020244 | .038797 |
| Mean absolute coordinate turn angle (degrees, nonzero v) | .622275 | 1.458871 |
| Held-out capped velocities | 3 | 5 |
| Minimum sampled spline metric eigenvalue all rows | .898063 | .956811 |

จุดปลายต่างจากเส้นตรงจริง แต่ความต่างน้อยเมื่อเทียบกับ standardized coordinate range. ใน diagnostic แยกต่างหาก เทียบกับตำแหน่ง proxy ที่สังเกตได้ใน observation ถัดไป (same group/adjacent only, 36/22 cases; ไม่ใช้ในการ train) coordinate RMSE แบบ persistence / straight / geodesic ได้แก่ .496372/.617490/.619953 ใน Cavari และ .603875/1.024676/1.039713 ใน Wooldridge. การเคลื่อนที่แบบ geodesic นี้ไม่ได้ทำนายตำแหน่ง proxy ถัดไปดีกว่าการสมมติว่าตำแหน่งคงเดิม. ไม่ใช่ข้อพิสูจน์ว่าคนไม่เคลื่อนตาม geodesic เนื่องจาก interaction coordinates และ v เป็น proxy ที่สมมติ

### 7. ความไวเชิงตัวเลขเมื่อ refine grid

คงพารามิเตอร์ PDE, train-only scales, utility และ readout coefficients เดิมทั้งหมด; เพิ่มกริดจาก 17 ไป 25 และ 33. Geodesic endpoint MAE vs grid17 บน grid33: Cavari .0000981; Wooldridge .0001649. Bending-only held-out Log Loss บน 17/25/33: Cavari .589018/.589000/.589261; Wooldridge .658021/.657818/.657875. ทิศทางผลหลักไม่เปลี่ยนจากการเพิ่ม grid เหล่านี้. ลด PDE time cap และ geodesic max step ลงครึ่งหนึ่งแล้วความต่างน้อยเช่นกัน (resolution_check.csv). นี่คือ empirical consistency ไม่ใช่ numerical convergence proof ทั่วไป

### 8. คำอธิบายและข้อเสนอการวิจัยที่ตามมา

การคำนวณ geodesic ถูกต้องในเชิง numerical verification แต่ความแม่นยำเชิงพยากรณ์เป็นอีกคำถามหนึ่ง. ภายใต้ initial velocity จากประวัติและ one-affine-unit horizon, metric field ในข้อมูลนี้สร้าง deflection เล็กมาก. Full trajectory score มักใกล้เคียง straight motion. แยก B ออกมาอาจช่วยจับ geometry signal เล็ก ๆ ได้ แต่ความได้เปรียบไม่สม่ำเสมอ ขนาด normalization ของ B เล็ก (training RMS ประมาณ .00225/.00233 utility units) และ curvature/metric-dependent signal ไม่ได้เทียบเท่าผลเชิงสาเหตุ. ควร preregister on new independent data และทดสอบ time calibration, velocity estimated from individual panel interactions, natural-gradient/forced trajectory alternative, velocity uncertainty, curvature-invariant comparisons, competing dynamical models ที่ complexity matched. หากศึกษานโยบายต้องใช้ outcome ด้าน social welfare และ causal identification ต่างหาก

ข้อจำกัด: สองชุดเป็นข้อมูล US aggregate ที่ทับซ้อนบางช่วง และมีการทดสอบซ้ำ. ข้อมูลข่าวสารและ reinforcement เดิมเป็น proxy ไม่ใช่การวัด manifold หรือ subjective credibility จริง. ข้อมูลย้อนหลังไม่มี real-time vintages ที่ตรวจได้ครบ. ไม่ได้แก้ geodesic บน future evolving metric เพราะ future sources ไม่ทราบ ณ จุดทำนาย. เลือก frozen snapshot, affine horizon และ speed cap เป็น experimental assumptions. ไม่ใช้การทำนายเพื่อชี้นำบุคคลหรือความนิยมทางการเมือง

แหล่งข้อมูลและวิธีรัน: README.md
