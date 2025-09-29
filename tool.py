import tkinter as tk
from tkinter import messagebox, simpledialog, ttk
import json
import os
import psycopg2
import threading
import time
from transformers import T5Tokenizer, MT5ForConditionalGeneration

# --- Model paraphrase ---
CKPT = 'chieunq/vietnamese-sentence-paraphase'
tokenizer = T5Tokenizer.from_pretrained(CKPT)
model = MT5ForConditionalGeneration.from_pretrained(CKPT)

def paraphase(text: str, max_length: int = 64, num_return_sequences: int = 3, max_retry: int = 10) -> str:
    for attempt in range(max_retry):
        inputs = tokenizer(text, padding='longest', max_length=max_length, return_tensors='pt')
        outputs = model.generate(
            **inputs,
            max_length=max_length,
            num_return_sequences=num_return_sequences,
            do_sample=True,
            top_k=50,
            top_p=0.9,
            temperature=0.8
        )
        candidate = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
        if candidate != text.strip():
            return candidate
    return text

def rewrite_string(text: str, num: int):
    results = []
    for i in range(1, num + 1):
        try:
            rewritten = paraphase(text)
            text = rewritten
            results.append({"key": str(i), "value": rewritten})
        except Exception as e:
            results.append({"key": str(i), "value": f"[ERROR] {e}"})
    return results

CONFIG_PATH = "db_config.json"

def save_config(config):
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(config, f)

def load_config():
    if os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return None

def connect_db(config):
    try:
        conn = psycopg2.connect(**config)
        return conn
    except Exception as e:
        messagebox.showerror("Lỗi kết nối DB", str(e))
        return None

def safe_load_titles(raw):
    if not raw:
        return []
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except Exception:
            return []
    if isinstance(raw, list):
        return raw
    return []
# --- UI ---
class ConfigWindow(tk.Tk):
    def __init__(self, on_success):
        super().__init__()
        self.title("Nhập cấu hình DB")
        self.geometry("400x300")
        self.on_success = on_success

        self.entries = {}
        fields = ["host", "port", "database", "user", "password"]
        for idx, field in enumerate(fields):
            tk.Label(self, text=field).grid(row=idx, column=0, padx=10, pady=5)
            entry = tk.Entry(self, show="*" if field == "password" else "")
            entry.grid(row=idx, column=1, padx=10, pady=5)
            self.entries[field] = entry

        tk.Button(self, text="Lưu & Tiếp tục", command=self.save_config).grid(row=len(fields), column=0, columnspan=2, pady=20)

        # Nếu đã có config thì tự động điền
        config = load_config()
        if config:
            for field in fields:
                self.entries[field].insert(0, config.get(field, ""))

    def save_config(self):
        config = {field: self.entries[field].get() for field in self.entries}
        save_config(config)
        self.destroy()
        self.on_success(config)

class MainWindow(tk.Tk):
    def __init__(self, db_config):
        super().__init__()
        self.title("Danh sách Movie")
        self.geometry("600x400")
        self.db_config = db_config
        self.current_mode = "title"  # Mặc định là title

        # Frame cho limit và search
        input_frame = tk.Frame(self)
        input_frame.pack(pady=10)
        
        # Limit input
        limit_frame = tk.Frame(input_frame)
        limit_frame.pack(pady=5)
        tk.Label(limit_frame, text="Nhập limit (để trống = lấy hết):").pack(side=tk.LEFT, padx=5)
        self.limit_entry = tk.Entry(limit_frame, width=10)
        self.limit_entry.pack(side=tk.LEFT, padx=5)
        
        # Search input
        search_frame = tk.Frame(input_frame)
        search_frame.pack(pady=5)
        tk.Label(search_frame, text="Tìm kiếm theo title:").pack(side=tk.LEFT, padx=5)
        self.search_entry = tk.Entry(search_frame, width=30)
        self.search_entry.pack(side=tk.LEFT, padx=5)
        
        # Thêm dropdown để chọn mode
        mode_frame = tk.Frame(self)
        mode_frame.pack(pady=5)
        tk.Label(mode_frame, text="Chế độ:").pack(side=tk.LEFT, padx=5)
        self.mode_var = tk.StringVar(value="title")
        self.mode_dropdown = ttk.Combobox(mode_frame, textvariable=self.mode_var, 
                                         values=["title", "description"], 
                                         state="readonly", width=15)
        self.mode_dropdown.pack(side=tk.LEFT, padx=5)
        self.mode_dropdown.bind("<<ComboboxSelected>>", self.on_mode_change)
        
        btn_frame = tk.Frame(self)
        btn_frame.pack(pady=5)
        self.load_btn = tk.Button(btn_frame, text="Lấy danh sách", command=self.load_movies)
        self.load_btn.grid(row=0, column=0, padx=5)
        self.search_btn = tk.Button(btn_frame, text="Tìm kiếm", command=self.search_movies)
        self.search_btn.grid(row=0, column=1, padx=5)
        self.gen_all_btn = tk.Button(btn_frame, text="Gen nhiều cho tất cả", command=self.gen_many_all)
        self.gen_all_btn.grid(row=0, column=2, padx=5)
        self.gen_more_btn = tk.Button(btn_frame, text="Gen thêm cho tất cả", command=self.gen_more_all)
        self.gen_more_btn.grid(row=0, column=3, padx=5)
        self.gen_range_btn = tk.Button(btn_frame, text="Gen nhiều trong khoảng", command=self.gen_many_range)
        self.gen_range_btn.grid(row=0, column=4, padx=5)
        self.gen_more_range_btn = tk.Button(btn_frame, text="Gen thêm trong khoảng", command=self.gen_more_range)
        self.gen_more_range_btn.grid(row=0, column=5, padx=5)
        
        # Thêm progress bar
        self.progress_frame = tk.Frame(self)
        self.progress_frame.pack(pady=5, fill=tk.X, padx=10)
        self.progress_bar = ttk.Progressbar(self.progress_frame, mode='indeterminate')
        self.progress_label = tk.Label(self.progress_frame, text="")
        self.progress_label.pack(pady=2)
        self.progress_bar.pack(fill=tk.X, pady=2)

        self.tree = ttk.Treeview(self, columns=("id", "title"), show="headings")
        self.tree.heading("id", text="ID")
        self.tree.heading("title", text="Title")
        self.tree.pack(fill=tk.BOTH, expand=True, pady=10)
        self.tree.bind("<Double-1>", self.on_select_movie)

        tk.Button(self, text="Thoát", command=self.quit).pack(pady=5)

    def show_loading(self, message="Đang xử lý..."):
        """Hiển thị loading state"""
        self.progress_label.config(text=message)
        self.progress_bar.start()
        self.load_btn.config(state='disabled')
        self.search_btn.config(state='disabled')
        self.gen_all_btn.config(state='disabled')
        self.gen_more_btn.config(state='disabled')
        self.gen_range_btn.config(state='disabled')
        self.gen_more_range_btn.config(state='disabled')
        self.update()

    def hide_loading(self):
        """Ẩn loading state"""
        self.progress_bar.stop()
        self.progress_label.config(text="")
        self.load_btn.config(state='normal')
        self.search_btn.config(state='normal')
        self.gen_all_btn.config(state='normal')
        self.gen_more_btn.config(state='normal')
        self.gen_range_btn.config(state='normal')
        self.gen_more_range_btn.config(state='normal')
        self.update()

    def load_movies(self):
        def load_movies_thread():
            try:
                self.show_loading("Đang tải danh sách movie...")
                limit_text = self.limit_entry.get().strip()
                conn = connect_db(self.db_config)
                if not conn:
                    self.hide_loading()
                    return
                
                self.tree.delete(*self.tree.get_children())
                with conn.cursor() as cur:
                    if limit_text:
                        # Có limit
                        try:
                            limit = int(limit_text)
                            cur.execute("SELECT id, title FROM movie ORDER BY id DESC LIMIT %s;", (limit,))
                        except ValueError:
                            self.hide_loading()
                            messagebox.showerror("Lỗi", "Limit phải là số nguyên.")
                            return
                    else:
                        # Không có limit - lấy hết
                        cur.execute("SELECT id, title FROM movie ORDER BY id DESC;")
                    
                    rows = cur.fetchall()
                    # Cập nhật UI trong main thread
                    self.after(0, lambda: self.update_tree_data(rows))
                    
            except Exception as e:
                self.after(0, lambda: messagebox.showerror("Lỗi DB", str(e)))
            finally:
                self.after(0, self.hide_loading)
                if 'conn' in locals():
                    conn.close()
        
        # Chạy trong thread riêng
        threading.Thread(target=load_movies_thread, daemon=True).start()

    def update_tree_data(self, rows):
        """Cập nhật dữ liệu tree trong main thread"""
        for row in rows:
            self.tree.insert("", "end", values=row)

    def search_movies(self):
        search_text = self.search_entry.get().strip()
        if not search_text:
            messagebox.showwarning("Cảnh báo", "Vui lòng nhập từ khóa tìm kiếm.")
            return
        
        def search_movies_thread():
            try:
                self.show_loading(f"Đang tìm kiếm '{search_text}'...")
                limit_text = self.limit_entry.get().strip()
                conn = connect_db(self.db_config)
                if not conn:
                    self.hide_loading()
                    return
                
                self.tree.delete(*self.tree.get_children())
                with conn.cursor() as cur:
                    if limit_text:
                        # Có limit
                        try:
                            limit = int(limit_text)
                            cur.execute("SELECT id, title FROM movie WHERE title ILIKE %s ORDER BY id DESC LIMIT %s;", 
                                       (f"%{search_text}%", limit))
                        except ValueError:
                            self.hide_loading()
                            messagebox.showerror("Lỗi", "Limit phải là số nguyên.")
                            return
                    else:
                        # Không có limit - lấy hết kết quả tìm kiếm
                        cur.execute("SELECT id, title FROM movie WHERE title ILIKE %s ORDER BY id DESC;", 
                                   (f"%{search_text}%",))
                    
                    rows = cur.fetchall()
                    # Cập nhật UI trong main thread
                    if not rows:
                        self.after(0, lambda: messagebox.showinfo("Thông báo", f"Không tìm thấy movie nào có title chứa '{search_text}'"))
                    else:
                        self.after(0, lambda: self.update_tree_data(rows))
                        
            except Exception as e:
                self.after(0, lambda: messagebox.showerror("Lỗi DB", str(e)))
            finally:
                self.after(0, self.hide_loading)
                if 'conn' in locals():
                    conn.close()
        
        # Chạy trong thread riêng
        threading.Thread(target=search_movies_thread, daemon=True).start()

    def gen_many_all(self):
        action_text = "title" if self.current_mode == "title" else "description"
        num = simpledialog.askinteger("Tạo nhiều", f"Nhập số lượng {action_text} muốn tạo cho mỗi movie:")
        if not num or num < 1:
            return
        
        def gen_many_all_thread():
            try:
                movies = [self.tree.item(iid, "values") for iid in self.tree.get_children()]
                if not movies:
                    self.after(0, lambda: messagebox.showwarning("Cảnh báo", "Không có movie nào để xử lý. Vui lòng tải danh sách trước."))
                    return
                
                self.show_loading(f"Đang gen {action_text}s cho {len(movies)} movies...")
                conn = connect_db(self.db_config)
                if not conn:
                    self.hide_loading()
                    return
                
                field_name = "descriptions" if self.current_mode == "description" else "titles"
                processed = 0
                
                with conn.cursor() as cur:
                    for movie_id, title in movies:
                        try:
                            if self.current_mode == "description":
                                # Lấy description để gen description mới
                                cur.execute("SELECT description FROM movie WHERE id = %s;", (movie_id,))
                                row = cur.fetchone()
                                main_text = row[0] if row and row[0] else ""
                            else:
                                # Lấy title để gen title mới
                                main_text = title
                            
                            rewrites = rewrite_string(main_text, num)
                            cur.execute(f"UPDATE movie SET {field_name} = %s WHERE id = %s;", (json.dumps(rewrites, ensure_ascii=False), movie_id))
                            conn.commit()
                            processed += 1
                            # Cập nhật progress
                            self.after(0, lambda p=processed, total=len(movies): 
                                     self.progress_label.config(text=f"Đã xử lý {p}/{total} movies..."))
                        except Exception as e:
                            print(f"Lỗi khi xử lý movie {movie_id}: {e}")
                            continue
                
                self.after(0, lambda: messagebox.showinfo("Thành công", f"Đã gen {action_text}s cho {processed}/{len(movies)} movies!"))
                self.after(0, self.load_movies)
                
            except Exception as e:
                self.after(0, lambda: messagebox.showerror("Lỗi DB", str(e)))
            finally:
                self.after(0, self.hide_loading)
                if 'conn' in locals():
                    conn.close()
        
        # Chạy trong thread riêng
        threading.Thread(target=gen_many_all_thread, daemon=True).start()

    def gen_more_all(self):
        action_text = "title" if self.current_mode == "title" else "description"
        num = simpledialog.askinteger("Tạo thêm", f"Nhập số lượng {action_text} muốn tạo thêm cho mỗi movie:")
        if not num or num < 1:
            return
        
        def gen_more_all_thread():
            try:
                movies = [self.tree.item(iid, "values") for iid in self.tree.get_children()]
                if not movies:
                    self.after(0, lambda: messagebox.showwarning("Cảnh báo", "Không có movie nào để xử lý. Vui lòng tải danh sách trước."))
                    return
                
                self.show_loading(f"Đang gen thêm {action_text}s cho {len(movies)} movies...")
                conn = connect_db(self.db_config)
                if not conn:
                    self.hide_loading()
                    return
                
                field_name = "descriptions" if self.current_mode == "description" else "titles"
                processed = 0
                
                with conn.cursor() as cur:
                    for movie_id, title in movies:
                        try:
                            # Lấy dữ liệu hiện có
                            cur.execute(f"SELECT {field_name} FROM movie WHERE id = %s;", (movie_id,))
                            row = cur.fetchone()
                            existing_data = safe_load_titles(row[0]) if row and row[0] else []
                            
                            # Lấy text gốc để gen
                            if self.current_mode == "description":
                                # Lấy description để gen description mới
                                cur.execute("SELECT description FROM movie WHERE id = %s;", (movie_id,))
                                row = cur.fetchone()
                                main_text = row[0] if row and row[0] else ""
                            else:
                                # Lấy title để gen title mới
                                main_text = title
                            
                            # Tạo thêm các title/description mới
                            new_rewrites = rewrite_string(main_text, num)
                            
                            # Thêm vào danh sách hiện có
                            for rewrite in new_rewrites:
                                rewrite["key"] = str(len(existing_data) + 1)
                                existing_data.append(rewrite)
                            
                            # Cập nhật database
                            cur.execute(f"UPDATE movie SET {field_name} = %s WHERE id = %s;", (json.dumps(existing_data, ensure_ascii=False), movie_id))
                            processed += 1
                            
                            # Cập nhật progress
                            self.after(0, lambda p=processed, total=len(movies): 
                                     self.progress_label.config(text=f"Đã xử lý {p}/{total} movies..."))
                        except Exception as e:
                            print(f"Lỗi khi xử lý movie {movie_id}: {e}")
                            continue
                
                conn.commit()
                self.after(0, lambda: messagebox.showinfo("Thành công", f"Đã gen thêm {action_text}s cho {processed}/{len(movies)} movies!"))
                self.after(0, self.load_movies)
                
            except Exception as e:
                self.after(0, lambda: messagebox.showerror("Lỗi DB", str(e)))
            finally:
                self.after(0, self.hide_loading)
                if 'conn' in locals():
                    conn.close()

        # Chạy trong thread riêng
        threading.Thread(target=gen_more_all_thread, daemon=True).start()

    def gen_many_range(self):
        # Nhập khoảng ID
        start_id = simpledialog.askinteger("Khoảng ID", "Nhập ID bắt đầu:")
        if start_id is None:
            return
        
        end_id = simpledialog.askinteger("Khoảng ID", "Nhập ID kết thúc:")
        if end_id is None:
            return
        
        if start_id > end_id:
            messagebox.showerror("Lỗi", "ID bắt đầu phải nhỏ hơn hoặc bằng ID kết thúc!")
            return
        
        action_text = "title" if self.current_mode == "title" else "description"
        num = simpledialog.askinteger("Tạo nhiều", f"Nhập số lượng {action_text} muốn tạo cho mỗi movie:")
        if not num or num < 1:
            return
        
        def gen_many_range_thread():
            try:
                self.show_loading(f"Đang gen {action_text}s cho movies trong khoảng ID {start_id}-{end_id}...")
                conn = connect_db(self.db_config)
                if not conn:
                    self.hide_loading()
                    return
                
                field_name = "descriptions" if self.current_mode == "description" else "titles"
                processed = 0
                
                with conn.cursor() as cur:
                    # Lấy danh sách movies trong khoảng ID
                    cur.execute("SELECT id, title FROM movie WHERE id BETWEEN %s AND %s ORDER BY id;", (start_id, end_id))
                    movies = cur.fetchall()
                    
                    if not movies:
                        self.after(0, lambda: messagebox.showinfo("Thông báo", f"Không tìm thấy movie nào trong khoảng ID {start_id}-{end_id}"))
                        return
                    
                    for movie_id, title in movies:
                        try:
                            if self.current_mode == "description":
                                # Lấy description để gen description mới
                                cur.execute("SELECT description FROM movie WHERE id = %s;", (movie_id,))
                                row = cur.fetchone()
                                main_text = row[0] if row and row[0] else ""
                            else:
                                # Lấy title để gen title mới
                                main_text = title
                            
                            rewrites = rewrite_string(main_text, num)
                            cur.execute(f"UPDATE movie SET {field_name} = %s WHERE id = %s;", (json.dumps(rewrites, ensure_ascii=False), movie_id))
                            conn.commit()
                            processed += 1
                            # Cập nhật progress
                            self.after(0, lambda p=processed, total=len(movies): 
                                     self.progress_label.config(text=f"Đã xử lý {p}/{total} movies..."))
                        except Exception as e:
                            print(f"Lỗi khi xử lý movie {movie_id}: {e}")
                            continue
                
                self.after(0, lambda: messagebox.showinfo("Thành công", f"Đã gen {action_text}s cho {processed}/{len(movies)} movies trong khoảng ID {start_id}-{end_id}!"))
                self.after(0, self.load_movies)
                
            except Exception as e:
                self.after(0, lambda: messagebox.showerror("Lỗi DB", str(e)))
            finally:
                self.after(0, self.hide_loading)
                if 'conn' in locals():
                    conn.close()
        
        # Chạy trong thread riêng
        threading.Thread(target=gen_many_range_thread, daemon=True).start()

    def gen_more_range(self):
        # Nhập khoảng ID
        start_id = simpledialog.askinteger("Khoảng ID", "Nhập ID bắt đầu:")
        if start_id is None:
            return
        
        end_id = simpledialog.askinteger("Khoảng ID", "Nhập ID kết thúc:")
        if end_id is None:
            return
        
        if start_id > end_id:
            messagebox.showerror("Lỗi", "ID bắt đầu phải nhỏ hơn hoặc bằng ID kết thúc!")
            return
        
        action_text = "title" if self.current_mode == "title" else "description"
        num = simpledialog.askinteger("Tạo thêm", f"Nhập số lượng {action_text} muốn tạo thêm cho mỗi movie:")
        if not num or num < 1:
            return
        
        def gen_more_range_thread():
            try:
                self.show_loading(f"Đang gen thêm {action_text}s cho movies trong khoảng ID {start_id}-{end_id}...")
                conn = connect_db(self.db_config)
                if not conn:
                    self.hide_loading()
                    return
                
                field_name = "descriptions" if self.current_mode == "description" else "titles"
                processed = 0
                
                with conn.cursor() as cur:
                    # Lấy danh sách movies trong khoảng ID
                    cur.execute("SELECT id, title FROM movie WHERE id BETWEEN %s AND %s ORDER BY id;", (start_id, end_id))
                    movies = cur.fetchall()
                    
                    if not movies:
                        self.after(0, lambda: messagebox.showinfo("Thông báo", f"Không tìm thấy movie nào trong khoảng ID {start_id}-{end_id}"))
                        return
                    
                    for movie_id, title in movies:
                        try:
                            # Lấy dữ liệu hiện có
                            cur.execute(f"SELECT {field_name} FROM movie WHERE id = %s;", (movie_id,))
                            row = cur.fetchone()
                            existing_data = safe_load_titles(row[0]) if row and row[0] else []
                            
                            # Lấy text gốc để gen
                            if self.current_mode == "description":
                                # Lấy description để gen description mới
                                cur.execute("SELECT description FROM movie WHERE id = %s;", (movie_id,))
                                row = cur.fetchone()
                                main_text = row[0] if row and row[0] else ""
                            else:
                                # Lấy title để gen title mới
                                main_text = title
                            
                            # Tạo thêm các title/description mới
                            new_rewrites = rewrite_string(main_text, num)
                            
                            # Thêm vào danh sách hiện có
                            for rewrite in new_rewrites:
                                rewrite["key"] = str(len(existing_data) + 1)
                                existing_data.append(rewrite)
                            
                            # Cập nhật database
                            cur.execute(f"UPDATE movie SET {field_name} = %s WHERE id = %s;", (json.dumps(existing_data, ensure_ascii=False), movie_id))
                            processed += 1
                            
                            # Cập nhật progress
                            self.after(0, lambda p=processed, total=len(movies): 
                                     self.progress_label.config(text=f"Đã xử lý {p}/{total} movies..."))
                        except Exception as e:
                            print(f"Lỗi khi xử lý movie {movie_id}: {e}")
                            continue
                
                conn.commit()
                self.after(0, lambda: messagebox.showinfo("Thành công", f"Đã gen thêm {action_text}s cho {processed}/{len(movies)} movies trong khoảng ID {start_id}-{end_id}!"))
                self.after(0, self.load_movies)
                
            except Exception as e:
                self.after(0, lambda: messagebox.showerror("Lỗi DB", str(e)))
            finally:
                self.after(0, self.hide_loading)
                if 'conn' in locals():
                    conn.close()

        # Chạy trong thread riêng
        threading.Thread(target=gen_more_range_thread, daemon=True).start()

    def on_mode_change(self, event):
        """Xử lý khi thay đổi mode trong dropdown"""
        self.current_mode = self.mode_var.get()
        
    def on_select_movie(self, event):
        selected = self.tree.focus()
        if not selected:
            return
        values = self.tree.item(selected, "values")
        movie_id, title = values
        
        # Smooth transition với fade effect
        self.fade_out()
        
        def open_detail():
            DetailWindow(self, self.db_config, movie_id, title, self.current_mode)
        
        # Delay một chút để tạo hiệu ứng mượt mà
        self.after(150, open_detail)

    def fade_out(self):
        """Tạo hiệu ứng fade out"""
        self.attributes('-alpha', 0.7)
        self.update()
        self.after(100, lambda: self.attributes('-alpha', 1.0))
class DetailWindow(tk.Toplevel):
    def __init__(self, parent, db_config, movie_id, title, mode="title"):
        super().__init__(parent)
        self.parent = parent
        self.db_config = db_config
        self.movie_id = movie_id
        self.mode = mode
        self.title(f"Chi tiết Movie ID {movie_id} - {mode.title()}")
        self.geometry("600x400")
        
        # Smooth fade in effect
        self.attributes('-alpha', 0.0)
        self.fade_in()

        tk.Label(self, text=f"Title: {title}").pack(pady=10)
        tk.Label(self, text=f"Chế độ: {mode.title()}").pack(pady=5)
        
        self.titles_listbox = tk.Listbox(self)
        self.titles_listbox.pack(fill=tk.BOTH, expand=True, pady=10)

        # Progress bar cho DetailWindow
        self.progress_frame = tk.Frame(self)
        self.progress_frame.pack(pady=5, fill=tk.X, padx=10)
        self.progress_bar = ttk.Progressbar(self.progress_frame, mode='indeterminate')
        self.progress_label = tk.Label(self.progress_frame, text="")
        self.progress_label.pack(pady=2)
        self.progress_bar.pack(fill=tk.X, pady=2)

        btn_frame = tk.Frame(self)
        btn_frame.pack(pady=10)
        action_text = "Title" if mode == "title" else "Description"
        self.add_btn = tk.Button(btn_frame, text=f"Thêm {action_text}", command=self.add_title)
        self.add_btn.grid(row=0, column=0, padx=5)
        self.gen_btn = tk.Button(btn_frame, text=f"Gen {action_text}", command=self.gen_title)
        self.gen_btn.grid(row=0, column=1, padx=5)
        self.gen_many_btn = tk.Button(btn_frame, text=f"Gen thêm nhiều {action_text}", command=self.gen_many_titles)
        self.gen_many_btn.grid(row=0, column=2, padx=5)
        self.edit_btn = tk.Button(btn_frame, text=f"Sửa {action_text}", command=self.edit_title)
        self.edit_btn.grid(row=0, column=3, padx=5)
        self.delete_btn = tk.Button(btn_frame, text=f"Xóa {action_text}", command=self.delete_title)
        self.delete_btn.grid(row=0, column=4, padx=5)
        self.delete_all_btn = tk.Button(btn_frame, text=f"Xóa tất cả {action_text}", command=self.delete_all_titles)
        self.delete_all_btn.grid(row=0, column=5, padx=5)
        tk.Button(btn_frame, text="Quay lại", command=self.go_back).grid(row=0, column=6, padx=5)

        self.load_titles()

    def fade_in(self):
        """Tạo hiệu ứng fade in"""
        alpha = 0.0
        def increase_alpha():
            nonlocal alpha
            alpha += 0.1
            self.attributes('-alpha', alpha)
            if alpha < 1.0:
                self.after(20, increase_alpha)
        increase_alpha()

    def show_loading(self, message="Đang xử lý..."):
        """Hiển thị loading state"""
        self.progress_label.config(text=message)
        self.progress_bar.start()
        self.add_btn.config(state='disabled')
        self.gen_btn.config(state='disabled')
        self.gen_many_btn.config(state='disabled')
        self.edit_btn.config(state='disabled')
        self.delete_btn.config(state='disabled')
        self.delete_all_btn.config(state='disabled')
        self.update()

    def hide_loading(self):
        """Ẩn loading state"""
        self.progress_bar.stop()
        self.progress_label.config(text="")
        self.add_btn.config(state='normal')
        self.gen_btn.config(state='normal')
        self.gen_many_btn.config(state='normal')
        self.edit_btn.config(state='normal')
        self.delete_btn.config(state='normal')
        self.delete_all_btn.config(state='normal')
        self.update()

    def load_titles(self):
        def load_titles_thread():
            try:
                self.show_loading("Đang tải dữ liệu...")
                conn = connect_db(self.db_config)
                if not conn:
                    self.hide_loading()
                    return
                
                with conn.cursor() as cur:
                    # Chọn field dựa trên mode
                    field_name = "descriptions" if self.mode == "description" else "titles"
                    cur.execute(f"SELECT {field_name} FROM movie WHERE id = %s;", (self.movie_id,))
                    row = cur.fetchone()
                    titles = safe_load_titles(row[0]) if row and row[0] else []
                    
                    # Cập nhật UI trong main thread
                    self.after(0, lambda: self.update_listbox_data(titles))
                    
            except Exception as e:
                self.after(0, lambda: messagebox.showerror("Lỗi DB", str(e)))
            finally:
                self.after(0, self.hide_loading)
                if 'conn' in locals():
                    conn.close()
        
        # Chạy trong thread riêng
        threading.Thread(target=load_titles_thread, daemon=True).start()

    def update_listbox_data(self, titles):
        """Cập nhật dữ liệu listbox trong main thread"""
        self.titles_listbox.delete(0, tk.END)
        for item in titles:
            self.titles_listbox.insert(tk.END, item["value"])

    def add_title(self):
        action_text = "Title" if self.mode == "title" else "Description"
        new_title = simpledialog.askstring(f"Thêm {action_text}", f"Nhập {action_text.lower()} mới:")
        if not new_title:
            return
        conn = connect_db(self.db_config)
        if not conn:
            return
        try:
            with conn.cursor() as cur:
                field_name = "descriptions" if self.mode == "description" else "titles"
                cur.execute(f"SELECT {field_name} FROM movie WHERE id = %s;", (self.movie_id,))
                row = cur.fetchone()
                titles = safe_load_titles(row[0]) if row and row[0] else []
                titles.append({"key": str(len(titles)+1), "value": new_title})
                cur.execute(f"UPDATE movie SET {field_name} = %s WHERE id = %s;", (json.dumps(titles, ensure_ascii=False), self.movie_id))
            conn.commit()
            self.load_titles()
        except Exception as e:
            messagebox.showerror("Lỗi DB", str(e))
        finally:
            conn.close()

    def gen_title(self):
        def gen_title_thread():
            try:
                action_text = "Title" if self.mode == "title" else "Description"
                self.show_loading(f"Đang gen {action_text.lower()}...")
                conn = connect_db(self.db_config)
                if not conn:
                    self.hide_loading()
                    return
                
                with conn.cursor() as cur:
                    field_name = "descriptions" if self.mode == "description" else "titles"
                    if self.mode == "description":
                        # Lấy description để gen description mới
                        cur.execute(f"SELECT description, {field_name} FROM movie WHERE id = %s;", (self.movie_id,))
                        row = cur.fetchone()
                        main_text = row[0] if row and row[0] else ""
                    else:
                        # Lấy title để gen title mới
                        cur.execute(f"SELECT title, {field_name} FROM movie WHERE id = %s;", (self.movie_id,))
                        row = cur.fetchone()
                        main_text = row[0] if row and row[0] else ""
                    
                    titles = safe_load_titles(row[1]) if row and row[1] else []
                    new_title = paraphase(main_text)
                    titles.append({"key": str(len(titles)+1), "value": new_title})
                    cur.execute(f"UPDATE movie SET {field_name} = %s WHERE id = %s;", (json.dumps(titles, ensure_ascii=False), self.movie_id))
                conn.commit()
                self.after(0, self.load_titles)
                
            except Exception as e:
                self.after(0, lambda: messagebox.showerror("Lỗi DB", str(e)))
            finally:
                self.after(0, self.hide_loading)
                if 'conn' in locals():
                    conn.close()
        
        # Chạy trong thread riêng
        threading.Thread(target=gen_title_thread, daemon=True).start()

    def gen_many_titles(self):
        action_text = "title" if self.mode == "title" else "description"
        num = simpledialog.askinteger("Tạo nhiều", f"Nhập số lượng {action_text} muốn tạo thêm:")
        if not num or num < 1:
            return
        
        def gen_many_titles_thread():
            try:
                self.show_loading(f"Đang tạo thêm {num} {action_text}s...")
                conn = connect_db(self.db_config)
                if not conn:
                    self.hide_loading()
                    return
                
                with conn.cursor() as cur:
                    field_name = "descriptions" if self.mode == "description" else "titles"
                    if self.mode == "description":
                        # Lấy description để gen description mới
                        cur.execute(f"SELECT description, {field_name} FROM movie WHERE id = %s;", (self.movie_id,))
                        row = cur.fetchone()
                        main_text = row[0] if row and row[0] else ""
                    else:
                        # Lấy title để gen title mới
                        cur.execute(f"SELECT title, {field_name} FROM movie WHERE id = %s;", (self.movie_id,))
                        row = cur.fetchone()
                        main_text = row[0] if row and row[0] else ""
                    
                    existing_titles = safe_load_titles(row[1]) if row and row[1] else []
                    
                    # Tạo thêm các title/description mới
                    new_rewrites = rewrite_string(main_text, num)
                    
                    # Thêm vào danh sách hiện có
                    for rewrite in new_rewrites:
                        rewrite["key"] = str(len(existing_titles) + 1)
                        existing_titles.append(rewrite)
                    
                    # Cập nhật database
                    cur.execute(f"UPDATE movie SET {field_name} = %s WHERE id = %s;", (json.dumps(existing_titles, ensure_ascii=False), self.movie_id))
                conn.commit()
                self.after(0, self.load_titles)
                
            except Exception as e:
                self.after(0, lambda: messagebox.showerror("Lỗi DB", str(e)))
            finally:
                self.after(0, self.hide_loading)
                if 'conn' in locals():
                    conn.close()
        
        # Chạy trong thread riêng
        threading.Thread(target=gen_many_titles_thread, daemon=True).start()

    def delete_title(self):
        idx = self.titles_listbox.curselection()
        if not idx:
            messagebox.showwarning("Cảnh báo", "Vui lòng chọn item cần xóa.")
            return
        
        # Confirm trước khi xóa
        action_text = "Title" if self.mode == "title" else "Description"
        if not messagebox.askyesno("Xác nhận xóa", f"Bạn có chắc chắn muốn xóa {action_text.lower()} này?"):
            return
            
        idx = idx[0]
        conn = connect_db(self.db_config)
        if not conn:
            return
        try:
            with conn.cursor() as cur:
                field_name = "descriptions" if self.mode == "description" else "titles"
                cur.execute(f"SELECT {field_name} FROM movie WHERE id = %s;", (self.movie_id,))
                row = cur.fetchone()
                titles = safe_load_titles(row[0]) if row and row[0] else []
                
                # Xoá item tại vị trí idx
                if idx < len(titles):
                    del titles[idx]
                
                # 🔑 Cập nhật lại key cho liền mạch từ 1 -> len
                for i, item in enumerate(titles, start=1):
                    if isinstance(item, dict) and "key" in item:
                        item["key"] = i
                
                cur.execute(
                    f"UPDATE movie SET {field_name} = %s WHERE id = %s;",
                    (json.dumps(titles, ensure_ascii=False), self.movie_id)
                )
            conn.commit()
            self.load_titles()
            messagebox.showinfo("Thành công", f"Đã xóa {action_text.lower()} thành công!")
        except Exception as e:
            messagebox.showerror("Lỗi DB", str(e))
        finally:
            conn.close()

    def delete_all_titles(self):
        # Confirm trước khi xóa tất cả
        action_text = "Title" if self.mode == "title" else "Description"
        if not messagebox.askyesno("Xác nhận xóa tất cả", 
                                 f"Bạn có chắc chắn muốn xóa TẤT CẢ {action_text.lower()}s?\n\nHành động này không thể hoàn tác!"):
            return
        
        conn = connect_db(self.db_config)
        if not conn:
            return
        try:
            with conn.cursor() as cur:
                field_name = "descriptions" if self.mode == "description" else "titles"
                # Xóa tất cả bằng cách set thành empty array
                cur.execute(f"UPDATE movie SET {field_name} = %s WHERE id = %s;", (json.dumps([], ensure_ascii=False), self.movie_id))
            conn.commit()
            self.load_titles()
            messagebox.showinfo("Thành công", f"Đã xóa tất cả {action_text.lower()}s thành công!")
        except Exception as e:
            messagebox.showerror("Lỗi DB", str(e))
        finally:
            conn.close()

    def edit_title(self):
        idx = self.titles_listbox.curselection()
        if not idx:
            return
        idx = idx[0]
        conn = connect_db(self.db_config)
        if not conn:
            return
        try:
            with conn.cursor() as cur:
                field_name = "descriptions" if self.mode == "description" else "titles"
                cur.execute(f"SELECT {field_name} FROM movie WHERE id = %s;", (self.movie_id,))
                row = cur.fetchone()
                titles = safe_load_titles(row[0]) if row and row[0] else []
                if idx < len(titles):
                    current_value = titles[idx]["value"]
                    action_text = "Title" if self.mode == "title" else "Description"
                    new_value = simpledialog.askstring(f"Sửa {action_text}", f"Nhập {action_text.lower()} mới:", initialvalue=current_value)
                    if new_value:
                        titles[idx]["value"] = new_value
                        cur.execute(f"UPDATE movie SET {field_name} = %s WHERE id = %s;", (json.dumps(titles, ensure_ascii=False), self.movie_id))
            conn.commit()
            self.load_titles()
        except Exception as e:
            messagebox.showerror("Lỗi DB", str(e))
        finally:
            conn.close()
    def go_back(self):
        # Smooth transition khi quay lại
        self.fade_out()
        self.after(200, lambda: [self.destroy(), self.parent.deiconify()])

    def fade_out(self):
        """Tạo hiệu ứng fade out"""
        alpha = 1.0
        def decrease_alpha():
            nonlocal alpha
            alpha -= 0.1
            self.attributes('-alpha', alpha)
            if alpha > 0.0:
                self.after(20, decrease_alpha)
        decrease_alpha()

def start_app():
    def on_config_success(config):
        main_win = MainWindow(config)
        main_win.mainloop()

    config_win = ConfigWindow(on_config_success)
    config_win.mainloop()

if __name__ == "__main__":
    start_app()