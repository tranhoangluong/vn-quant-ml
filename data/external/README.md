# data/external

Dữ liệu tự thu thập thủ công, **được phép commit** (nhỏ, không có bản quyền):

- `vn30_membership.csv`: lịch sử thành phần VN30 theo từng kỳ review (tháng 1 và tháng 7),
  dạng snapshot: cột `effective_date,ticker`, mỗi kỳ đúng 30 dòng (đủ rổ, không chỉ phần
  thay đổi). `effective_date` là phiên đầu tiên rổ mới có hiệu lực; rổ giữ nguyên tới kỳ
  sau. Dòng bắt đầu bằng `#` là ghi chú. Đây là chỗ xử lý survivorship bias, rủi ro lớn
  nhất của dữ liệu miễn phí.
- `vn30_changes.csv`: mã thêm/bớt của từng kỳ kèm nguồn, để đối chiếu với
  `vn30_membership.csv`. Cột `effective_date,added,removed,source`; `added`/`removed` là
  các mã cách nhau bởi dấu cách, để trống nếu kỳ đó không đổi, `?` nếu chưa rõ.
  Kiểm tra hai file khớp nhau và khớp với giá: `python scripts/check_membership.py`.
- `holidays_vn.csv`: ngày nghỉ lễ sàn HOSE (nếu cần lịch giao dịch chuẩn).
- `listing_overrides.csv`: ngày bắt đầu lịch sử hợp lệ của mã đã được tái sử dụng; dữ liệu
  trước ngày này bị loại khỏi panel. Các cột: `ticker,start_date,note`, trong đó `start_date`
  dùng định dạng `YYYY-MM-DD` và `note` ghi lý do/nguồn xác định ngày bắt đầu. Thêm một dòng
  khi nguồn dữ liệu ghép lịch sử của mã cũ với một công ty niêm yết sau đó dưới cùng ticker.
  Ví dụ: VHM bắt đầu từ ngày Vinhomes niêm yết HOSE, 2018-05-17.
