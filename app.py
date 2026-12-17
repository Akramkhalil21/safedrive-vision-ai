import os
import csv
import time
import platform
from tkinter import filedialog
from datetime import datetime
import cv2
from PIL import Image
import customtkinter as ctk
import pygame
from detector import DriverMonitor

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

STATE_STYLES = {
    "ALERT": {
        "bg": "#064e3b",
        "accent": "#10b981",
        "label": "DRIVER ALERT — SAFE",
        "sub": "Eyes forward, normal vigilance metrics"
    },
    "YAWNING": {
        "bg": "#78350f",
        "accent": "#f59e0b",
        "label": "FATIGUE WARNING — YAWNING",
        "sub": "Early drowsiness detected. Recommend rest break"
    },
    "TEXTING": {
        "bg": "#7c2d12",
        "accent": "#f97316",
        "label": "DISTRACTION — PHONE / TEXTING",
        "sub": "Visual attention diverted from road"
    },
    "FALLING ASLEEP": {
        "bg": "#7f1d1d",
        "accent": "#ef4444",
        "label": "CRITICAL ALERT — FALLING ASLEEP",
        "sub": "Prolonged eye closure! Immediate wake alarm"
    }
}


class DriverSafetyApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("AegisDrive AI — Driver Drowsiness & Distraction Monitor")
        self.geometry("1240x780")
        self.minsize(1100, 700)
        self.configure(fg_color="#0b0f19")

        pygame.mixer.init()
        self.alarm_sound = None
        self.alarm_path = None
        self._auto_load_default_sound()

        self.monitor = DriverMonitor()
        self.cap = None
        self.running = False
        self.prev_time = time.time()
        self.last_logged_state = "ALERT"
        self.last_beep_time = 0
        self.incident_counts = {"YAWNING": 0, "TEXTING": 0, "FALLING ASLEEP": 0}

        os.makedirs("logs", exist_ok=True)
        self.log_path = os.path.join("logs", f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
        with open(self.log_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Timestamp", "Event", "EAR", "MAR"])

        self._build_ui()

    def _auto_load_default_sound(self):
        if os.path.exists("assets"):
            for fname in os.listdir("assets"):
                if fname.lower().endswith((".wav", ".mp3", ".ogg")):
                    self._load_sound_file(os.path.join("assets", fname))
                    break

    def _load_sound_file(self, path):
        try:
            self.alarm_sound = pygame.mixer.Sound(path)
            self.alarm_path = path
            return True
        except Exception:
            self.alarm_sound = None
            return False

    def _build_ui(self):
        self.grid_columnconfigure(0, weight=3)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(1, weight=1)

        # Header Bar
        header = ctk.CTkFrame(self, fg_color="#111827", corner_radius=14, height=64)
        header.grid(row=0, column=0, columnspan=2, sticky="ew", padx=18, pady=(16, 10))
        header.grid_propagate(False)

        ctk.CTkLabel(
            header,
            text="AEGISDRIVE AI",
            font=ctk.CTkFont(family="Segoe UI", size=20, weight="bold"),
            text_color="#f8fafc"
        ).pack(side="left", padx=(20, 8))

        ctk.CTkLabel(
            header,
            text="Real-Time Driver Drowsiness & Distraction Detection",
            font=ctk.CTkFont(size=13),
            text_color="#94a3b8"
        ).pack(side="left")

        self.btn_toggle = ctk.CTkButton(
            header,
            text="Start Camera",
            width=140,
            height=36,
            corner_radius=10,
            font=ctk.CTkFont(size=13, weight="bold"),
            fg_color="#2563eb",
            hover_color="#1d4ed8",
            command=self.toggle_camera
        )
        self.btn_toggle.pack(side="right", padx=18)

        # Left Panel: Video + Status Banner
        left_panel = ctk.CTkFrame(self, fg_color="#111827", corner_radius=16)
        left_panel.grid(row=1, column=0, sticky="nsew", padx=(18, 10), pady=(0, 18))
        left_panel.grid_rowconfigure(0, weight=1)
        left_panel.grid_columnconfigure(0, weight=1)

        self.video_label = ctk.CTkLabel(
            left_panel,
            text="Camera Feed Offline\nClick 'Start Camera' to begin real-time monitoring",
            font=ctk.CTkFont(size=15),
            text_color="#64748b",
            fg_color="#0f172a",
            corner_radius=12
        )
        self.video_label.grid(row=0, column=0, sticky="nsew", padx=16, pady=(16, 12))

        self.status_banner = ctk.CTkFrame(left_panel, fg_color="#064e3b", corner_radius=12, height=78)
        self.status_banner.grid(row=1, column=0, sticky="ew", padx=16, pady=(0, 16))
        self.status_banner.grid_propagate(False)

        self.status_title = ctk.CTkLabel(
            self.status_banner,
            text="SYSTEM READY — STANDBY",
            font=ctk.CTkFont(size=18, weight="bold"),
            text_color="#ecfdf5"
        )
        self.status_title.pack(anchor="w", padx=18, pady=(12, 0))

        self.status_sub = ctk.CTkLabel(
            self.status_banner,
            text="Awaiting video input stream",
            font=ctk.CTkFont(size=12),
            text_color="#a7f3d0"
        )
        self.status_sub.pack(anchor="w", padx=18)

        # Right Panel: Telemetry & Controls
        right_panel = ctk.CTkFrame(self, fg_color="#111827", corner_radius=16)
        right_panel.grid(row=1, column=1, sticky="nsew", padx=(0, 18), pady=(0, 18))

        ctk.CTkLabel(
            right_panel,
            text="LIVE TELEMETRY",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#64748b"
        ).pack(anchor="w", padx=18, pady=(16, 6))

        metrics_grid = ctk.CTkFrame(right_panel, fg_color="transparent")
        metrics_grid.pack(fill="x", padx=14)
        metrics_grid.grid_columnconfigure((0, 1), weight=1)

        self.card_ear = self._create_metric_card(metrics_grid, "EYE ASPECT RATIO", "0.000", 0, 0)
        self.card_mar = self._create_metric_card(metrics_grid, "MOUTH ASPECT RATIO", "0.000", 0, 1)
        self.card_fps = self._create_metric_card(metrics_grid, "STREAM FPS", "0", 1, 0)
        self.card_alerts = self._create_metric_card(metrics_grid, "TOTAL ALERTS", "0", 1, 1)

        # Calibration Sliders
        ctk.CTkLabel(
            right_panel,
            text="THRESHOLD CALIBRATION",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#64748b"
        ).pack(anchor="w", padx=18, pady=(14, 4))

        self.ear_label = ctk.CTkLabel(right_panel, text="Eye Closure Threshold: 0.22", font=ctk.CTkFont(size=12))
        self.ear_label.pack(anchor="w", padx=18)
        self.ear_slider = ctk.CTkSlider(
            right_panel, from_=0.15, to=0.32, number_of_steps=34, command=self._update_thresholds
        )
        self.ear_slider.set(0.22)
        self.ear_slider.pack(fill="x", padx=18, pady=(2, 8))

        self.mar_label = ctk.CTkLabel(right_panel, text="Yawn Threshold: 0.58", font=ctk.CTkFont(size=12))
        self.mar_label.pack(anchor="w", padx=18)
        self.mar_slider = ctk.CTkSlider(
            right_panel, from_=0.40, to=0.80, number_of_steps=40, command=self._update_thresholds
        )
        self.mar_slider.set(0.58)
        self.mar_slider.pack(fill="x", padx=18, pady=(2, 10))

        # Audio Alert Selector
        ctk.CTkLabel(
            right_panel,
            text="ALARM AUDIO",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#64748b"
        ).pack(anchor="w", padx=18, pady=(6, 4))

        sound_name = os.path.basename(self.alarm_path) if self.alarm_path else "Default System Beep"
        self.sound_label = ctk.CTkLabel(
            right_panel, text=f"Active: {sound_name}", font=ctk.CTkFont(size=11), text_color="#94a3b8"
        )
        self.sound_label.pack(anchor="w", padx=18, pady=(0, 6))

        audio_btns = ctk.CTkFrame(right_panel, fg_color="transparent")
        audio_btns.pack(fill="x", padx=18, pady=(0, 10))
        audio_btns.grid_columnconfigure((0, 1), weight=1)

        ctk.CTkButton(
            audio_btns,
            text="Select Sound",
            height=30,
            corner_radius=8,
            fg_color="#1e293b",
            hover_color="#334155",
            font=ctk.CTkFont(size=12),
            command=self._choose_sound_file
        ).grid(row=0, column=0, sticky="ew", padx=(0, 4))

        ctk.CTkButton(
            audio_btns,
            text="Test Sound",
            height=30,
            corner_radius=8,
            fg_color="#1e293b",
            hover_color="#334155",
            font=ctk.CTkFont(size=12),
            command=lambda: self._trigger_audio_alarm(force=True)
        ).grid(row=0, column=1, sticky="ew", padx=(4, 0))

        # Event Log Feed
        ctk.CTkLabel(
            right_panel,
            text="RECENT INCIDENT LOG",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#64748b"
        ).pack(anchor="w", padx=18, pady=(4, 4))

        self.log_box = ctk.CTkTextbox(
            right_panel,
            fg_color="#0f172a",
            text_color="#cbd5e1",
            corner_radius=10,
            font=ctk.CTkFont(family="Consolas", size=11)
        )
        self.log_box.pack(fill="both", expand=True, padx=16, pady=(0, 16))
        self._append_log("System initialized. Ready.")
        if self.alarm_path:
            self._append_log(f"Loaded sound: {os.path.basename(self.alarm_path)}")

    def _choose_sound_file(self):
        file_path = filedialog.askopenfilename(
            title="Select Alarm Audio File",
            filetypes=[("Audio Files", "*.wav *.mp3 *.ogg"), ("All Files", "*.*")]
        )
        if file_path:
            if self._load_sound_file(file_path):
                name = os.path.basename(file_path)
                self.sound_label.configure(text=f"Active: {name}")
                self._append_log(f"Alarm sound set to: {name}")
            else:
                self._append_log("ERROR: Could not load selected audio file.")

    def _create_metric_card(self, parent, title, initial_val, row, col):
        card = ctk.CTkFrame(parent, fg_color="#0f172a", corner_radius=12, height=70)
        card.grid(row=row, column=col, sticky="ew", padx=4, pady=4)
        card.grid_propagate(False)

        ctk.CTkLabel(
            card, text=title, font=ctk.CTkFont(size=10, weight="bold"), text_color="#64748b"
        ).pack(anchor="w", padx=12, pady=(8, 0))

        val_label = ctk.CTkLabel(
            card, text=initial_val, font=ctk.CTkFont(size=20, weight="bold"), text_color="#f8fafc"
        )
        val_label.pack(anchor="w", padx=12)
        return val_label

    def _update_thresholds(self, _=None):
        ear_val = round(self.ear_slider.get(), 2)
        mar_val = round(self.mar_slider.get(), 2)
        self.monitor.ear_thresh = ear_val
        self.monitor.mar_thresh = mar_val
        self.ear_label.configure(text=f"Eye Closure Threshold: {ear_val:.2f}")
        self.mar_label.configure(text=f"Yawn Threshold: {mar_val:.2f}")

    def _append_log(self, message):
        ts = datetime.now().strftime("%H:%M:%S")
        self.log_box.insert("end", f"[{ts}] {message}\n")
        self.log_box.see("end")

    def _trigger_audio_alarm(self, force=False):
        now = time.time()
        if force or (now - self.last_beep_time > 1.5):
            self.last_beep_time = now
            if self.alarm_sound is not None:
                if not pygame.mixer.get_busy():
                    self.alarm_sound.play()
            elif platform.system() == "Windows":
                import winsound
                winsound.Beep(1200, 250)
            else:
                print("\a", end="", flush=True)

    def toggle_camera(self):
        if not self.running:
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                self._append_log("ERROR: Unable to access webcam.")
                return
            self.running = True
            self.btn_toggle.configure(text="Stop Camera", fg_color="#dc2626", hover_color="#b91c1c")
            self._append_log("Webcam stream started.")
            self._update_frame()
        else:
            self.running = False
            if self.cap:
                self.cap.release()
            self.btn_toggle.configure(text="Start Camera", fg_color="#2563eb", hover_color="#1d4ed8")
            self.video_label.configure(image="", text="Camera Feed Stopped")
            self._append_log("Webcam stream stopped.")

    def _update_frame(self):
        if not self.running:
            return

        ret, frame = self.cap.read()
        if ret:
            frame = cv2.flip(frame, 1)
            annotated, data = self.monitor.process_frame(frame)

            now = time.time()
            fps = int(1.0 / max(now - self.prev_time, 1e-5))
            self.prev_time = now

            state = data["state"]
            style = STATE_STYLES[state]
            self.status_banner.configure(fg_color=style["bg"])
            self.status_title.configure(text=style["label"], text_color=style["accent"])
            self.status_sub.configure(text=style["sub"])

            self.card_ear.configure(text=f"{data['ear']:.3f}")
            self.card_mar.configure(text=f"{data['mar']:.3f}")
            self.card_fps.configure(text=str(fps))

            if state != "ALERT":
                if state in ("FALLING ASLEEP", "TEXTING"):
                    self._trigger_audio_alarm()
                if state != self.last_logged_state:
                    self.incident_counts[state] += 1
                    total = sum(self.incident_counts.values())
                    self.card_alerts.configure(text=str(total))
                    self._append_log(f"{state} (EAR={data['ear']}, MAR={data['mar']})")
                    with open(self.log_path, "a", newline="") as f:
                        csv.writer(f).writerow([datetime.now().isoformat(), state, data["ear"], data["mar"]])
            else:
                if self.alarm_sound is not None:
                    self.alarm_sound.stop()

            self.last_logged_state = state

            rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(rgb)
            ctk_img = ctk.CTkImage(light_image=img, dark_image=img, size=(780, 500))
            self.video_label.configure(image=ctk_img, text="")

        self.after(15, self._update_frame)

    def on_close(self):
        self.running = False
        if self.cap:
            self.cap.release()
        pygame.mixer.quit()
        self.destroy()


if __name__ == "__main__":
    app = DriverSafetyApp()
    app.protocol("WM_DELETE_WINDOW", app.on_close)
    app.mainloop()