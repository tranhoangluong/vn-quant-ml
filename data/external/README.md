# data/external

Dữ liệu tự thu thập thủ công, **được phép commit** (nhỏ, không có bản quyền):

- `vn30_membership.csv`: lịch sử thành phần VN30 theo từng kỳ review (tháng 1 và tháng 7),
  lấy từ thông cáo của HOSE. Cột: `effective_date,ticker,action` (`action` = add|remove),
  hoặc dạng snapshot `effective_date,ticker`. Đây là chỗ xử lý survivorship bias,
  rủi ro lớn nhất của dữ liệu miễn phí.
- `holidays_vn.csv`: ngày nghỉ lễ sàn HOSE (nếu cần lịch giao dịch chuẩn).
- `listing_overrides.csv`: ngày bắt đầu lịch sử hợp lệ của mã đã được tái sử dụng; dữ liệu
  trước ngày này bị loại khỏi panel. Các cột: `ticker,start_date,note`, trong đó `start_date`
  dùng định dạng `YYYY-MM-DD` và `note` ghi lý do/nguồn xác định ngày bắt đầu. Thêm một dòng
  khi nguồn dữ liệu ghép lịch sử của mã cũ với một công ty niêm yết sau đó dưới cùng ticker.
  Ví dụ: VHM bắt đầu từ ngày Vinhomes niêm yết HOSE, 2018-05-17.
