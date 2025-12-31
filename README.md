# PBL3 - DQN điều khiển đèn giao thông (SUMO/TraCI)

Dự án huấn luyện DQN điều khiển 1 junction TLS trong SUMO bằng state lane-based 80-cell binary. Actions lấy trực tiếp từ TLS program thực tế và được kiểm tra hợp lệ bằng controlledLinks. Tất cả tham số chạy được quản lý trong `experiment_config.yaml`.

## 1) Yêu cầu cài đặt

- SUMO đã cài và có TraCI:
  - set biến môi trường `SUMO_HOME` trỏ tới thư mục SUMO, hoặc
  - thêm `SUMO/bin` vào `PATH` để gọi được `sumo` / `sumo-gui`.
- Python 3.8+ (Windows)

Cài deps:

```powershell
cd C:\Users\halem\PBL3
python -m venv .venv
.venv\Scripts\Activate
pip install -U pip
pip install -r .\pbl3_paper\requirements.txt
```

## 2) Luồng chạy nhanh

- Kiểm tra TLS và phase: `inspect_tls_and_lanes.py` / `smoke_test_phase_control.py`
- Train DQN và DDQN: `train_dqn.py`, `train_ddqn.py`
- Eval FDS vs DQN vs DDQN: `eval.py`
- Vẽ histogram từ CSV (không cần SUMO): `plot_eval_only.py`

Chỉ cần chạy theo thứ tự trong mục 6 là đủ.

## 3) Cấu hình thí nghiệm (experiment_config.yaml)

Các giá trị chính đang dùng:

- episodes=100, repeats=3, eval_sims=100
- sim_seconds=5400, vehicles=1000
- Weibull(shape=2)
- tỉ lệ hướng đi: straight=0.6, turning=0.25, u-turn=0.15
- depart_lane="best", depart_speed="auto" (SUMO tự chọn tốc độ xuất phát)
- eval_depart_speed="auto"
- action_phase_indices = [0, 2, 4, 6]
- timing mode (chọn 1):
  - `STRICT_MATCH_README` -> green_step=10, yellow_time=4 (ép bằng TraCI)
  - `KEEP_TLS_NATIVE` -> dùng duration native trong TLS program
- DQN baseline: 80 -> 400 -> 400 -> 4 (layer1 linear, layer2 ReLU)
- Replay buffer, epsilon schedule, target update lấy từ config

Thay đổi config thì cần train/eval lại để đồng bộ kết quả.

## 4) Mô tả mô hình, state, actions, metrics

### 4.1 State (80 binary cells)

- 4 arms, mỗi arm có 2 lane-group:
  - TR group: Through + Through+Right
  - LU group: Left + U-turn
- Mỗi group chia 10 cells theo khoảng cách đến junction.
- Thứ tự state cố định:
  `[E_TR, E_LU, W_TR, W_LU, N_TR, N_LU, S_TR, S_LU] x 10 cells`.

### 4.2 Actions (4 green phases)

- A0 -> phase 0 (EW thẳng + rẽ phải)
- A1 -> phase 2 (NS thẳng + rẽ phải)
- A2 -> phase 4 (EW rẽ trái + quay đầu, KHÔNG thẳng)
- A3 -> phase 6 (NS rẽ trái + quay đầu, KHÔNG thẳng)

Phase semantics được kiểm tra tự động bằng controlledLinks + state string. Nếu phase vi phạm (ví dụ phase 4/6 có thẳng), train/eval sẽ dừng và in lỗi.

### 4.3 Metrics

- w_t: cumulative waiting time của tất cả xe trên incoming lanes.
- nwt: negative cumulative waiting time = tổng reward âm trong episode.
- vqs: cumulative vehicle queue size = tổng số xe dừng trên incoming lanes mỗi decision tick.

### 4.4 DQN baseline

- Kiến trúc: 80 -> 400 -> 400 -> 4
- Đầu vào là state 80 chiều, đầu ra là Q-value cho 4 action-id (0..3)
- 2 mạng: online và target, update theo `target_update_every`
- TD target DQN:

`y = r + (1 - done) * gamma * max_a Q_target(s', a)`

Loss chỉ dùng Q(s, a_taken) để đúng thuật toán DQN gốc.

### 4.5 Double DQN + Dueling

Double DQN tách bước chọn action và bước đánh giá:

`a* = argmax_a Q_online(s', a)`  
`y  = r + (1 - done) * gamma * Q_target(s', a*)`

Dueling tách 2 head sau trunk chung:

- Value head `V(s)` (1 unit)
- Advantage head `A(s,a)` (4 units)

Kết hợp theo công thức:

`Q(s,a) = V(s) + (A(s,a) - mean_a A(s,a))`

`V(s)` học giá trị chung của trạng thái, `A(s,a)` học lợi thế từng action so với trung bình. Cách tách này giúp học nhanh hơn trong những trạng thái mà các action có tác động tương tự.

## 5) Scenario

Scenario hiện tại:
- `scenario/project_scenario`
- `scenario/project_scenario/osm.sumocfg`
- TLS ID nằm trong `experiment_config.yaml`.
- sumocfg chỉ chứa net; routes được inject từ scripts (per seed).

## 6) Hướng dẫn chạy (PowerShell)

### 6.0 Kiểm tra nhanh (khuyến nghị)

```powershell
python .\tools\inspect_tls_and_lanes.py --sumocfg .\scenario\project_scenario\osm.sumocfg --tls-id GS_cluster_6164917307_6164917332_6164917334_6164917335 --gui 0
python .\tools\smoke_test_phase_control.py --sumocfg .\scenario\project_scenario\osm.sumocfg --tls-id GS_cluster_6164917307_6164917332_6164917334_6164917335 --seed 0 --log-every 5
```

### 6.1 Generate routes cho eval (tùy chọn)

```powershell
python .\tools\gen_routes.py --config .\experiment_config.yaml --seeds (0..99)
```

Routes lưu vào `results/routes`. Nếu chưa có, `eval.py` sẽ tự động tạo.

### 6.2 Train DQN (3 runs x 100 episodes)

```powershell
python .\pbl3_paper\train_dqn.py --config .\experiment_config.yaml
```

Chỉ chạy 1 run:

```powershell
python .\pbl3_paper\train_dqn.py --config .\experiment_config.yaml --run-start 2 --run-end 2
```

Outputs:
- `results/training/run1.csv`
- `results/training/run2.csv`
- `results/training/run3.csv`
- `results/training/run{1..3}_model.keras`

Theo dõi tiến độ:
- `results/training/progress.txt`

### 6.3 Train Double DQN + Dueling

```powershell
python .\pbl3_ddqn\train_ddqn.py --config .\experiment_config.yaml
```

Outputs:
- `results/training_ddqn/run{1..3}.csv`
- `results/training_ddqn/run{1..3}_model.keras`

### 6.4 Vẽ đồ thị training (avg_nwt / avg_vqs)
Vẽ trung bình cho DQN:

```powershell
python .\pbl3_paper\plot_training_avg.py --training-dir .\results\training --runs 1 2 3
```

Outputs:
- `results/training/avg_nwt.png`
- `results/training/avg_vqs.png`

Vẽ trung bình cho DDQN:

```powershell
python .\pbl3_paper\plot_training_avg.py --training-dir .\results\training_ddqn --runs 1 2 3
```

Outputs:
- `results/training_ddqn/avg_nwt.png`
- `results/training_ddqn/avg_vqs.png`

### 6.5 Evaluate (FDS vs DQN vs DDQN)
Chọn model dqn và ddqn để đánh giá chung với fds

```powershell
python .\pbl3_paper\eval.py --config .\experiment_config.yaml --model .\results\training\run1_model.keras --model-ddqn .\results\training_ddqn\run1_model.keras
```

Outputs:
- `results/eval/eval.csv`
- `results/eval/stats.txt`

### 6.6 Vẽ histogram từ eval.csv (không cần SUMO)

```powershell
python .\tools\plot_eval_only.py --csv .\results\eval\eval.csv --outdir .\results\eval
```

Outputs:
- `results/eval/eval_nwt.png`
- `results/eval/eval_vqs.png`
- `results/eval/eval_hist.png`

### 6.7 Chạy DQN trong SUMO-GUI (quan sát trực tiếp)

```powershell
python .\tools\run_dqn_gui.py --config .\experiment_config.yaml --model .\results\training\run1_model.keras
```

## 7) Kết quả

### 7.1 Training

DQN baseline:

![Avg cumulative negative wait time](results/training/avg_nwt.png)

![Avg cumulative vehicle queue size](results/training/avg_vqs.png)

DDQN + Dueling (Ours):

![Avg cumulative negative wait time (DDQN)](results/training_ddqn/avg_nwt.png)

![Avg cumulative vehicle queue size (DDQN)](results/training_ddqn/avg_vqs.png)

Với nwt (tổng reward âm), đường nwt tăng dần cho thấy agent giảm thời gian chờ theo episode. Với vqs, đường giảm dần cho thấy hàng đợi tích lũy giảm theo thời gian train. DQN giảm ổn định và nhanh hơn ở nửa sau, DDQN giảm chậm hơn và dao động nhẹ ở giai đoạn đầu. Cả hai đều học được xu hướng giảm hàng đợi, nhưng DQN cải thiện rõ hơn trong bộ kết quả hiện tại.

### 7.2 Evaluation

![Eval histogram](results/eval/eval_hist.png)

Theo `results/eval/stats.txt`, DQN giảm nwt_abs từ 10762.155 xuống 8335.713 (giảm ~22.5%), vqs từ 1387.380 xuống 1214.310 (giảm ~12.5%). Kiểm định t-test trái cho thấy mean_diff < 0 với t_score rất âm và p_value ~ 0, nghĩa là cải thiện có ý nghĩa thống kê. DDQN cũng giảm so với FDS (nwt_abs giảm ~8.4%, vqs giảm ~7.9%), nhưng mức giảm nhỏ hơn DQN trong đợt kết quả hiện tại. Histogram cho thấy phân bố của DQN dịch sang trái rõ rệt so với FDS, trong khi DDQN dịch trái ít hơn và chưa tốt bằng DQN ở lần chạy này.

## 8) Kết luận và thảo luận

Tổng thể, DQN baseline đạt mức cải thiện tốt nhất trong bộ thí nghiệm hiện tại, còn DDQN + Dueling vẫn cải thiện so với FDS nhưng chưa vượt DQN. Điều này có thể đến từ các yếu tố: (1) số lượng episode và traffic pattern chưa đủ để DDQN phát huy lợi thế giảm overestimation, (2) kiến trúc và siêu tham số đang tối ưu hơn cho DQN baseline, (3) dữ liệu giao thông có tính ổn định cao nên DQN học nhanh, trong khi DDQN cần nhiều mẫu hơn để ổn định lợi thế của từng action. Nếu muốn đánh giá DDQN công bằng hơn, có thể tăng số lần train (repeats), kéo dài training episodes, hoặc thử điều chỉnh epsilon schedule và target update cadence, nhưng cần giữ cấu hình nhất quán để so sánh trực tiếp.

## 9) Lỗi thường gặp

- TLS ID sai: cập nhật `project.tls_id` trong `experiment_config.yaml`.
- Phase semantics fail: sửa TLS program hoặc mapping phase, rồi chạy lại.
- SUMO không tìm thấy: set `SUMO_HOME` hoặc thêm `SUMO/bin` vào `PATH`.
- Eval không vẽ được: chạy `tools/plot_eval_only.py` để vẽ lại từ `eval.csv`.

## 10) Cấu trúc thư mục chính

```
PBL3/
  experiment_config.yaml
  README.md
  pbl3_shared/
    env_sumo_cells.py
    sumo_lane_cells.py
  pbl3_paper/
    baseline_fds.py
    model_baseline.py
    train_dqn.py
    plot_training_avg.py
    eval.py
    requirements.txt
  pbl3_ddqn/
    model_ddqn.py
    train_ddqn.py
  tools/
    dqn_quickcheck.py
    gen_routes.py
    inspect_tls_and_lanes.py
    plot_eval_only.py
    plot_eval_compare.py
    smoke_test_phase_control.py
    run_dqn_gui.py
  scenario/
    project_scenario/
      osm.sumocfg
      osm.net.xml.gz
  results/
    training/
      avg_nwt.png
      avg_vqs.png
      run1.csv
      run2.csv
      run3.csv
      run1_model.keras
      run2_model.keras
      run3_model.keras
    training_ddqn/
      avg_nwt.png
      avg_vqs.png
      run1.csv
      run2.csv
      run3.csv
      run1_model.keras
      run2_model.keras
      run3_model.keras
    eval/
      eval.csv
      stats.txt
      eval_nwt.png
      eval_vqs.png
      eval_hist.png
```
