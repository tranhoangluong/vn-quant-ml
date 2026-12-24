# Nhật ký thí nghiệm

Ghi **mọi** cấu hình đã chạy, kể cả thất bại. Số dòng ở đây là `n_trials` cho Deflated Sharpe.

| Ngày | Run | Config | Thay đổi so với lần trước | IC | IC t-NW | IC t-NW21 | Sharpe net | Coverage | Ghi chú |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| 2026-12-18 | 20261218-091508_E00_baseline_momentum | E00_baseline_momentum | Baseline momentum 12-1, không hiệu chỉnh bất định | 0.03285 | 2.9001 | 2.3087 | | | 1.965 ngày; spread q5−q1 = 0.00155 |
| 2026-12-18 | 20261218-091531_E00b_baseline_ridge | E00b_baseline_ridge | Ridge alpha=1.0 trên 26 feature, không tune, không hiệu chỉnh bất định | 0.03064 | 3.2321 | 2.6224 | | | 1.965 ngày; spread q5−q1 = 0.00484 |
| 2026-12-24 | 20261224-094954_E01_lgbm_point | E01_lgbm_point | LightGBM params mặc định (base.yaml, thêm seed/deterministic), early stopping L2 trên valid, không tune | 0.01378 | 1.6770 | 1.4978 | | | best_iteration 1–260 (trung vị 8,5); kém hai baseline nhưng chênh lệch không có ý nghĩa: IC E01−E00 = −0.019 (t-NW21 −1.37), E01−E00b = −0.017 (t −1.86) |

Ghi chú 2026-12-24: E00 và E00b được chạy lại (run 20261224-094917, 20261224-094934) chỉ để bảng trong `reports/tables/` có thêm cột `ic_tstat_nw_long`, `ic_tstat_nonoverlap`; kết quả trùng khớp từng chữ số với lần chạy 2026-12-18 nên **không** tính là trial mới. Cột IC t-NW21 = Newey-West lag 21 (`evaluation.nw_lags_long`).
