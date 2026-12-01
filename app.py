import os
import time
from datetime import datetime
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk
import cv2
import pandas as pd
from processor import detect_single_face, recognize_face, train_models

DATASET_DIR = "dataset"
ATTENDANCE_DIR = "attendance"
STUDENTS_CSV = "registered_students.csv"

os.makedirs(DATASET_DIR, exist_ok=True)
os.makedirs(ATTENDANCE_DIR, exist_ok=True)


class FaceAttendanceApp:
    def __init__(self, root):
        self.root = root
        background = "#f1f5f9"
        card_background = "#ffffff"
        text_color = "#0f172a"
        muted_color = "#64748b"

        self.root.title("Face Attendance | Dashboard")
        self.root.geometry("1020x740")
        self.root.minsize(860, 680)
        self.root.configure(bg=background)

        style = ttk.Style(self.root)
        if "clam" in style.theme_names():
            style.theme_use("clam")
        style.configure("App.TFrame", background=background)
        style.configure("Card.TFrame", background=card_background)
        style.configure(
            "PageTitle.TLabel",
            background=background,
            foreground=text_color,
            font=("Segoe UI", 20, "bold"),
        )
        style.configure(
            "PageSubtitle.TLabel",
            background=background,
            foreground=muted_color,
            font=("Segoe UI", 10),
        )
        style.configure(
            "CardTitle.TLabel",
            background=card_background,
            foreground=text_color,
            font=("Segoe UI", 12, "bold"),
        )
        style.configure(
            "CardHint.TLabel",
            background=card_background,
            foreground=muted_color,
            font=("Segoe UI", 9),
        )
        style.configure(
            "Field.TLabel",
            background=card_background,
            foreground="#334155",
            font=("Segoe UI", 9, "bold"),
        )
        style.configure(
            "TEntry",
            font=("Segoe UI", 11),
            padding=(10, 8),
            fieldbackground=card_background,
        )
        style.configure(
            "Accent.TButton",
            font=("Segoe UI", 10, "bold"),
            padding=(12, 12),
            background="#2563eb",
            foreground="#ffffff",
        )
        style.map(
            "Accent.TButton",
            background=[("active", "#1d4ed8"), ("pressed", "#1e40af")],
            foreground=[("disabled", "#cbd5e1")],
        )
        style.configure(
            "Action.TButton",
            font=("Segoe UI", 10, "bold"),
            padding=(12, 12),
            background="#e2e8f0",
            foreground=text_color,
        )
        style.map("Action.TButton", background=[("active", "#cbd5e1")])
        style.configure(
            "Utility.TButton",
            font=("Segoe UI", 9, "bold"),
            padding=(10, 9),
            background=card_background,
            foreground="#334155",
        )
        style.map("Utility.TButton", background=[("active", "#f1f5f9")])
        style.configure("Treeview", font=("Segoe UI", 9), rowheight=27)
        style.configure(
            "Treeview.Heading",
            font=("Segoe UI", 9, "bold"),
            background="#e2e8f0",
            foreground=text_color,
        )

        header = tk.Frame(self.root, bg="#0f172a", padx=30, pady=20)
        header.pack(fill=tk.X)
        header.columnconfigure(0, weight=1)
        tk.Label(
            header,
            text="FACE ATTENDANCE",
            font=("Segoe UI", 18, "bold"),
            bg="#0f172a",
            fg="#f8fafc",
        ).grid(row=0, column=0, sticky="w")
        tk.Label(
            header,
            text="Student registration  ·  Recognition  ·  Attendance",
            font=("Segoe UI", 10),
            bg="#0f172a",
            fg="#cbd5e1",
        ).grid(row=1, column=0, sticky="w", pady=(3, 0))
        tk.Label(
            header,
            text="LOCAL DESKTOP APP",
            font=("Segoe UI", 8, "bold"),
            bg="#1e293b",
            fg="#93c5fd",
            padx=12,
            pady=7,
        ).grid(row=0, column=1, rowspan=2, sticky="e")

        content = ttk.Frame(self.root, style="App.TFrame", padding=(30, 22, 30, 14))
        content.pack(fill=tk.BOTH, expand=True)
        content.columnconfigure(0, weight=1)

        ttk.Label(content, text="Dashboard", style="PageTitle.TLabel").pack(anchor="w")
        ttk.Label(
            content,
            text="Manage student enrollment, model training, and attendance from one place.",
            style="PageSubtitle.TLabel",
        ).pack(anchor="w", pady=(4, 17))

        form_card = ttk.Frame(content, style="Card.TFrame", padding=18)
        form_card.pack(fill=tk.X, pady=(0, 14))
        form_card.columnconfigure(0, weight=1)
        form_card.columnconfigure(1, weight=1)
        ttk.Label(
            form_card, text="Student details", style="CardTitle.TLabel"
        ).grid(row=0, column=0, columnspan=2, sticky="w")
        ttk.Label(
            form_card,
            text="Enter the student information before capturing face samples.",
            style="CardHint.TLabel",
        ).grid(row=1, column=0, columnspan=2, sticky="w", pady=(3, 13))

        self.enrollment_var = tk.StringVar()
        ttk.Label(form_card, text="Enrollment ID", style="Field.TLabel").grid(
            row=2, column=0, sticky="w", padx=(0, 12)
        )
        ttk.Label(form_card, text="Student name", style="Field.TLabel").grid(
            row=2, column=1, sticky="w"
        )
        ttk.Entry(form_card, textvariable=self.enrollment_var).grid(
            row=3, column=0, sticky="ew", padx=(0, 12), pady=(5, 0)
        )
        self.name_var = tk.StringVar()
        ttk.Entry(form_card, textvariable=self.name_var).grid(
            row=3, column=1, sticky="ew", pady=(5, 0)
        )
        ttk.Button(
            form_card,
            text="Clear fields",
            style="Utility.TButton",
            command=lambda: (self.enrollment_var.set(""), self.name_var.set("")),
        ).grid(row=4, column=1, sticky="e", pady=(10, 0))

        workflow_card = ttk.Frame(content, style="Card.TFrame", padding=18)
        workflow_card.pack(fill=tk.X, pady=(0, 14))
        workflow_card.columnconfigure((0, 1, 2), weight=1, uniform="workflow")
        ttk.Label(
            workflow_card, text="Attendance workflow", style="CardTitle.TLabel"
        ).grid(row=0, column=0, columnspan=3, sticky="w")
        ttk.Label(
            workflow_card,
            text="Complete the first two steps before starting attendance.",
            style="CardHint.TLabel",
        ).grid(row=1, column=0, columnspan=3, sticky="w", pady=(3, 14))

        self._create_action_card(
            workflow_card,
            "1. Capture images",
            "Collect face samples for a student.",
            self.take_images,
            "Action.TButton",
            0,
        )
        self._create_action_card(
            workflow_card,
            "2. Train model",
            "Update recognition using the dataset.",
            self.train_images,
            "Action.TButton",
            1,
        )
        self._create_action_card(
            workflow_card,
            "3. Take attendance",
            "Start a live camera attendance session.",
            self.automatic_attendance,
            "Accent.TButton",
            2,
        )

        tools_card = ttk.Frame(content, style="Card.TFrame", padding=18)
        tools_card.pack(fill=tk.X, pady=(0, 14))
        tools_card.columnconfigure((0, 1, 2), weight=1, uniform="tools")
        ttk.Label(tools_card, text="Records & recognition", style="CardTitle.TLabel").grid(
            row=0, column=0, columnspan=3, sticky="w", pady=(0, 12)
        )
        ttk.Button(
            tools_card,
            text="Browse image",
            style="Utility.TButton",
            command=self.browse_and_recognize,
        ).grid(row=1, column=0, sticky="ew", padx=(0, 8))
        ttk.Button(
            tools_card,
            text="View attendance sheets",
            style="Utility.TButton",
            command=self.check_sheets,
        ).grid(row=1, column=1, sticky="ew", padx=4)
        ttk.Button(
            tools_card,
            text="Registered students",
            style="Utility.TButton",
            command=self.view_registered_students,
        ).grid(row=1, column=2, sticky="ew", padx=(8, 0))

        self.status_lbl = tk.Label(
            content,
            text="Status: Ready",
            font=("Segoe UI", 10, "bold"),
            bg="#059669",
            fg="white",
            anchor="w",
            padx=14,
            pady=11,
        )
        self.status_lbl.pack(fill=tk.X, side=tk.BOTTOM, pady=(2, 0))
        ttk.Label(
            content,
            text="Face Attendance System  ·  Data is stored locally on this computer",
            style="PageSubtitle.TLabel",
        ).pack(anchor="w", side=tk.BOTTOM, pady=(10, 0))

    def _create_action_card(
        self, parent, title, description, command, button_style, column
    ):
        card = ttk.Frame(parent, style="Card.TFrame")
        card.grid(row=2, column=column, sticky="nsew", padx=(0 if column == 0 else 8, 8))
        ttk.Button(
            card, text=title, command=command, style=button_style
        ).pack(fill=tk.X)
        ttk.Label(
            card,
            text=description,
            style="CardHint.TLabel",
            wraplength=230,
            justify=tk.LEFT,
        ).pack(anchor="w", pady=(7, 0))

    def update_status(self, msg, color="#10b981"):
        self.status_lbl.config(text=f"Status: {msg}", bg=color)
        self.root.update()

    def take_images(self):
        """Captures frontal single-face images for student registration."""
        enrollment = self.enrollment_var.get().strip()
        name = self.name_var.get().strip()

        if not enrollment or not name:
            messagebox.showwarning("Input Error", "Please enter both Enrollment and Name.")
            return

        student_folder = os.path.join(DATASET_DIR, f"{enrollment}_{name}")
        os.makedirs(student_folder, exist_ok=True)

        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            messagebox.showerror("Camera Error", "Could not access webcam.")
            return

        self.update_status("Capturing Images... Look straight at the camera.", "#3b82f6")
        count = 0
        target_samples = 10

        while count < target_samples:
            ret, frame = cap.read()
            if not ret:
                break

            display = frame.copy()
            face_box = detect_single_face(frame)

            if face_box is not None:
                x, y, w, h = face_box
                cv2.rectangle(display, (x, y), (x + w, y + h), (0, 255, 0), 2)
                face_crop = frame[y : y + h, x : x + w]
                count += 1
                img_path = os.path.join(student_folder, f"{name}_{count}.jpg")
                cv2.imwrite(img_path, face_crop)
                cv2.putText(
                    display,
                    f"Captured: {count}/{target_samples}",
                    (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2,
                )
            else:
                cv2.putText(
                    display,
                    "Ensure ONE frontal face is visible",
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2,
                )

            cv2.imshow("Registration - Press Q to Cancel", display)
            if cv2.waitKey(150) & 0xFF == ord("q"):
                break

        cap.release()
        cv2.destroyAllWindows()

        self._register_student_record(enrollment, name)
        self.update_status(
            f"Saved {count} images for {name} ({enrollment}). Click 'Train Images'."
        )

    def _register_student_record(self, enrollment, name):
        if os.path.exists(STUDENTS_CSV) and os.path.getsize(STUDENTS_CSV) > 0:
            try:
                df = pd.read_csv(STUDENTS_CSV, dtype=str)
            except pd.errors.EmptyDataError:
                df = pd.DataFrame(columns=["Enrollment", "Name", "Registered_Date"])
        else:
            df = pd.DataFrame(columns=["Enrollment", "Name", "Registered_Date"])

        if enrollment not in df["Enrollment"].values:
            new_row = pd.DataFrame(
                [[enrollment, name, datetime.now().strftime("%Y-%m-%d")]],
                columns=["Enrollment", "Name", "Registered_Date"],
            )
            df = pd.concat([df, new_row], ignore_index=True)
            df.to_csv(STUDENTS_CSV, index=False)

    def train_images(self):
        self.update_status("Training Enhanced LBP (R=2) & PCA Eigenfaces...", "#f59e0b")
        success, msg = train_models(DATASET_DIR)
        if success:
            self.update_status(msg, "#10b981")
            messagebox.showinfo("Training Complete", msg)
        else:
            self.update_status(msg, "#ef4444")
            messagebox.showerror("Training Error", msg)

    def browse_and_recognize(self):
        """Browses a static image file and runs face detection + recognition."""
        file_path = filedialog.askopenfilename(
            title="Select Face Image",
            filetypes=[
                ("Image Files", "*.jpg *.jpeg *.png *.bmp *.pgm"),
                ("All Files", "*.*"),
            ],
        )
        if not file_path:
            return

        img = cv2.imread(file_path)
        if img is None:
            messagebox.showerror("Image Error", "Unable to read the selected image.")
            return

        face_box = detect_single_face(img)
        if face_box is None:
            self.update_status("No single frontal face detected in browsed image.", "#ef4444")
            messagebox.showwarning(
                "Detection Result",
                "Could not detect a single frontal face in the selected image.",
            )
            return

        x, y, w, h = face_box
        face_crop = img[y : y + h, x : x + w]
        result = recognize_face(face_crop)

        display = img.copy()
        if result is not None:
            enrollment, name = result
            label_text = f"{enrollment} - {name}"
            cv2.rectangle(display, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(
                display,
                label_text,
                (x, max(25, y - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
            )
            self.update_status(f"Browsed Image Recognized: {name} ({enrollment})", "#10b981")
            cv2.imshow("Browse & Recognize Result - Press Any Key to Close", display)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        else:
            cv2.rectangle(display, (x, y), (x + w, y + h), (0, 0, 255), 2)
            cv2.putText(
                display,
                "Unrecognized / Unknown",
                (x, max(25, y - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2,
            )
            self.update_status("Browsed Image: Face Unrecognized.", "#ef4444")
            cv2.imshow("Browse & Recognize Result - Press Any Key to Close", display)
            cv2.waitKey(0)
            cv2.destroyAllWindows()

    def automatic_attendance(self):
        """Real-Time Face Recognition & Excel Attendance Logging."""
        subject = simpledialog.askstring(
            "Enter Subject", "Enter Subject Name (e.g., DataStructure):"
        )
        if not subject or not subject.strip():
            return
        subject = subject.strip()

        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            messagebox.showerror("Camera Error", "Could not access webcam.")
            return

        self.update_status(f"Scanning faces for {subject}... Press 'Q' to finish.", "#3b82f6")
        marked_today = set()
        start_time = time.time()
        timeout_seconds = 15
        timed_out = False
        camera_error = False

        while True:
            ret, frame = cap.read()
            if not ret:
                camera_error = True
                break

            display = frame.copy()
            face_box = detect_single_face(frame)

            if face_box is not None:
                x, y, w, h = face_box
                face_crop = frame[y : y + h, x : x + w]
                result = recognize_face(face_crop)

                if result is not None:
                    enrollment, name = result
                    cv2.rectangle(display, (x, y), (x + w, y + h), (0, 255, 0), 2)

                    if enrollment in marked_today:
                        cv2.putText(
                            display,
                            f"{name} - Already Marked!",
                            (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.75,
                            (0, 255, 255),
                            2,
                        )
                    else:
                        marked_today.add(enrollment)
                        self._save_attendance_excel(subject, enrollment, name)
                        cv2.putText(
                            display,
                            f"{enrollment} - {name} (Marked)",
                            (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.75,
                            (0, 255, 0),
                            2,
                        )
                        self.update_status(
                            f"Attendance Marked: {name} ({enrollment})", "#10b981"
                        )
                    start_time = time.time()
                else:
                    cv2.rectangle(display, (x, y), (x + w, y + h), (0, 0, 255), 2)
                    cv2.putText(
                        display,
                        "Unknown / Verifying...",
                        (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.75,
                        (0, 0, 255),
                        2,
                    )
            else:
                cv2.putText(
                    display,
                    "Single Frontal Face Required",
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (0, 165, 255),
                    2,
                )

            cv2.imshow(f"Automatic Attendance ({subject}) - Press Q to Exit", display)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
            if len(marked_today) == 0 and (time.time() - start_time) > timeout_seconds:
                timed_out = True
                break

        cap.release()
        cv2.destroyAllWindows()

        recognized_count = len(marked_today)
        if camera_error:
            self.update_status("Camera stream ended unexpectedly.", "#ef4444")
            messagebox.showwarning(
                "Attendance Interrupted",
                f"The camera stream ended unexpectedly.\n"
                f"Subject: {subject}\n"
                f"Unique students recognized: {recognized_count}\n"
                "Any attendance recorded before the interruption remains saved.",
            )
            return

        if timed_out:
            outcome = f"No recognized face was found within {timeout_seconds} seconds."
        elif recognized_count == 0:
            outcome = "No faces were recognized in this session."
        else:
            outcome = "Attendance session completed."

        self.update_status(
            f"Session complete: {recognized_count} student(s) recognized for {subject}.",
            "#10b981" if recognized_count else "#f59e0b",
        )
        messagebox.showinfo(
            "Attendance Session Complete",
            f"{outcome}\n"
            f"Subject: {subject}\n"
            f"Unique students recognized: {recognized_count}\n"
            f"Attendance folder: {os.path.abspath(ATTENDANCE_DIR)}",
        )

    def _save_attendance_excel(self, subject, enrollment, name):
        """Writes attendance to Excel (.xlsx)."""
        now = datetime.now()
        date_str = now.strftime("%Y-%m-%d")
        time_str = now.strftime("%H:%M:%S")
        file_path = os.path.join(ATTENDANCE_DIR, f"{subject}_{date_str}.xlsx")

        new_entry = pd.DataFrame(
            [[enrollment, name, date_str, time_str]],
            columns=["Enrollment", "Name", "Date", "Time"],
        )

        if os.path.exists(file_path):
            existing_df = pd.read_excel(file_path, dtype=str)
            if enrollment not in existing_df["Enrollment"].values:
                updated_df = pd.concat([existing_df, new_entry], ignore_index=True)
                updated_df.to_excel(file_path, index=False)
        else:
            new_entry.to_excel(file_path, index=False)

    def check_sheets(self):
        """Opens a tabbed window to view individual Excel sheets and a consolidated summary."""
        sheets = sorted(
            [
                f
                for f in os.listdir(ATTENDANCE_DIR)
                if f.lower().endswith(".xlsx") and not f.startswith("Consolidated_Summary")
            ]
        )
        if not sheets:
            messagebox.showinfo("Check Sheets", "No attendance Excel sheets found yet.")
            return

        win = tk.Toplevel(self.root)
        win.title("Attendance Sheets & Consolidated Summary")
        win.geometry("760x440")

        notebook = ttk.Notebook(win)
        notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # --- Tab 1: Individual Subject Sheets ---
        tab_individual = tk.Frame(notebook)
        notebook.add(tab_individual, text="Individual Sheets")

        top_bar = tk.Frame(tab_individual, pady=8)
        top_bar.pack(fill=tk.X, padx=10)

        tk.Label(top_bar, text="Select Sheet:", font=("Helvetica", 11, "bold")).pack(
            side=tk.LEFT, padx=(0, 8)
        )
        sheet_var = tk.StringVar(value=sheets[0])
        combo = ttk.Combobox(
            top_bar, textvariable=sheet_var, values=sheets, state="readonly", width=38
        )
        combo.pack(side=tk.LEFT, padx=(0, 10))

        tree_ind = ttk.Treeview(tab_individual, show="headings")
        tree_ind.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))

        def load_selected_sheet(*_):
            path = os.path.join(ATTENDANCE_DIR, sheet_var.get())
            df = pd.read_excel(path, dtype=str).fillna("")
            tree_ind.delete(*tree_ind.get_children())
            tree_ind["columns"] = list(df.columns)
            for col in df.columns:
                tree_ind.heading(col, text=col)
                tree_ind.column(col, width=150, anchor="center")
            for _, row in df.iterrows():
                tree_ind.insert("", tk.END, values=list(row))

        combo.bind("<<ComboboxSelected>>", load_selected_sheet)
        tk.Button(top_bar, text="Refresh", command=load_selected_sheet).pack(side=tk.LEFT)
        load_selected_sheet()

        # --- Tab 2: Consolidated Summary Across All Sessions ---
        tab_summary = tk.Frame(notebook)
        notebook.add(tab_summary, text="Consolidated Summary")

        sum_top = tk.Frame(tab_summary, pady=8)
        sum_top.pack(fill=tk.X, padx=10)

        subject_filter_var = tk.StringVar(value="All Subjects")
        tk.Label(sum_top, text="Filter Subject:", font=("Helvetica", 11, "bold")).pack(
            side=tk.LEFT, padx=(0, 8)
        )
        subj_combo = ttk.Combobox(
            sum_top, textvariable=subject_filter_var, state="readonly", width=25
        )
        subj_combo.pack(side=tk.LEFT, padx=(0, 10))

        tree_sum = ttk.Treeview(tab_summary, show="headings")
        tree_sum.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))

        summary_holder = {"df": pd.DataFrame()}

        def build_consolidated_df():
            all_sheets = sorted(
                [
                    f
                    for f in os.listdir(ATTENDANCE_DIR)
                    if f.lower().endswith(".xlsx")
                    and not f.startswith("Consolidated_Summary")
                ]
            )
            records = []
            subjects = set()

            for fname in all_sheets:
                # Filename pattern: <Subject>_<YYYY-MM-DD>.xlsx
                base = os.path.splitext(fname)[0]
                subj_name = base.rsplit("_", 1)[0] if "_" in base else base
                subjects.add(subj_name)

                df = pd.read_excel(os.path.join(ATTENDANCE_DIR, fname), dtype=str).fillna("")
                if "Enrollment" not in df.columns or "Name" not in df.columns:
                    continue

                for _, r in df.iterrows():
                    records.append(
                        {
                            "SessionFile": fname,
                            "Subject": subj_name,
                            "Enrollment": r["Enrollment"].strip(),
                            "Name": r["Name"].strip(),
                        }
                    )

            subj_combo["values"] = ["All Subjects"] + sorted(subjects)
            selected_subj = subject_filter_var.get()

            if selected_subj != "All Subjects":
                filtered_sheets = [
                    f
                    for f in all_sheets
                    if (os.path.splitext(f)[0].rsplit("_", 1)[0] if "_" in f else f)
                    == selected_subj
                ]
                filtered_records = [r for r in records if r["Subject"] == selected_subj]
            else:
                filtered_sheets = all_sheets
                filtered_records = records

            total_sessions = len(filtered_sheets)

            # Seed with all registered students so 0-attendance students also appear
            student_map = {}
            if os.path.exists(STUDENTS_CSV) and os.path.getsize(STUDENTS_CSV) > 0:
                try:
                    reg_df = pd.read_csv(STUDENTS_CSV, dtype=str).fillna("")
                except pd.errors.EmptyDataError:
                    reg_df = pd.DataFrame()
                for _, r in reg_df.iterrows():
                    enr = r.get("Enrollment", "").strip()
                    if not enr:
                        continue
                    student_map[enr] = {
                        "Name": r.get("Name", "").strip(),
                        "Sessions": set(),
                        "Subjects": set(),
                    }

            for rec in filtered_records:
                enr = rec["Enrollment"]
                if enr not in student_map:
                    student_map[enr] = {
                        "Name": rec["Name"],
                        "Sessions": set(),
                        "Subjects": set(),
                    }
                student_map[enr]["Sessions"].add(rec["SessionFile"])
                student_map[enr]["Subjects"].add(rec["Subject"])

            rows = []
            for enr, info in sorted(student_map.items()):
                attended = len(info["Sessions"])
                pct = (attended / total_sessions * 100.0) if total_sessions > 0 else 0.0
                rows.append(
                    {
                        "Enrollment": enr,
                        "Name": info["Name"],
                        "Attended": attended,
                        "Total Sessions": total_sessions,
                        "Attendance %": f"{pct:.1f}%",
                        "Subjects": ", ".join(sorted(info["Subjects"])) or "None",
                    }
                )

            return pd.DataFrame(rows)

        def load_summary(*_):
            df_sum = build_consolidated_df()
            summary_holder["df"] = df_sum
            tree_sum.delete(*tree_sum.get_children())
            if df_sum.empty:
                return
            tree_sum["columns"] = list(df_sum.columns)
            widths = {
                "Enrollment": 110,
                "Name": 140,
                "Attended": 85,
                "Total Sessions": 105,
                "Attendance %": 105,
                "Subjects": 170,
            }
            for col in df_sum.columns:
                tree_sum.heading(col, text=col)
                tree_sum.column(col, width=widths.get(col, 120), anchor="center")
            for _, row in df_sum.iterrows():
                tree_sum.insert("", tk.END, values=list(row))

        def export_summary():
            df_sum = summary_holder["df"]
            if df_sum.empty:
                messagebox.showwarning("Export Summary", "No summary data to export.")
                return
            tag = subject_filter_var.get().replace(" ", "_")
            date_str = datetime.now().strftime("%Y-%m-%d")
            out_path = os.path.join(
                ATTENDANCE_DIR, f"Consolidated_Summary_{tag}_{date_str}.xlsx"
            )
            df_sum.to_excel(out_path, index=False)
            self.update_status(f"Exported summary to {out_path}", "#10b981")
            messagebox.showinfo("Export Complete", f"Saved consolidated summary:\n{out_path}")

        subj_combo.bind("<<ComboboxSelected>>", load_summary)
        tk.Button(sum_top, text="Refresh", command=load_summary).pack(
            side=tk.LEFT, padx=(0, 8)
        )
        tk.Button(
            sum_top,
            text="Export Summary Excel",
            command=export_summary,
            bg="#86efac",
            font=("Helvetica", 10, "bold"),
        ).pack(side=tk.LEFT)

        load_summary()

    def view_registered_students(self):
        if not os.path.exists(STUDENTS_CSV) or os.path.getsize(STUDENTS_CSV) == 0:
            messagebox.showinfo("Registered Students", "No students registered yet.")
            return

        try:
            df = pd.read_csv(STUDENTS_CSV, dtype=str)
        except pd.errors.EmptyDataError:
            messagebox.showinfo("Registered Students", "No students registered yet.")
            return

        win = tk.Toplevel(self.root)
        win.title("Registered Students")
        win.geometry("450x300")

        tree = ttk.Treeview(win, columns=list(df.columns), show="headings")
        for col in df.columns:
            tree.heading(col, text=col)
            tree.column(col, width=140, anchor="center")
        for _, row in df.iterrows():
            tree.insert("", tk.END, values=list(row))
        tree.pack(fill=tk.BOTH, expand=True)


if __name__ == "__main__":
    root = tk.Tk()
    app = FaceAttendanceApp(root)
    root.mainloop()