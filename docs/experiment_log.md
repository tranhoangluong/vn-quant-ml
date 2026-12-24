# Nhật ký thí nghiệm

Ghi **mọi** cấu hình đã chạy, kể cả thất bại. Số dòng ở đây là `n_trials` cho Deflated Sharpe.

| Ngày | Run | Config | Thay đổi so với lần trước | IC | IC t-NW | Sharpe net | Coverage | Ghi chú |
|---|---|---|---|---:|---:|---:|---:|---|
| 2026-12-18 | 20261218-091508_E00_baseline_momentum | E00_baseline_momentum | Baseline momentum 12-1, không hiệu chỉnh bất định | 0.03285 | 2.9001 | | | 1.965 ngày; spread q5−q1 = 0.00155 |
| 2026-12-18 | 20261218-091531_E00b_baseline_ridge | E00b_baseline_ridge | Ridge alpha=1.0 trên 26 feature, không tune, không hiệu chỉnh bất định | 0.03064 | 3.2321 | | | 1.965 ngày; spread q5−q1 = 0.00484 |
