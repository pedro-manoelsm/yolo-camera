import os
import cv2
import threading
import time
import csv
import subprocess
from datetime import timedelta
import tkinter as tk
from tkinter import filedialog, messagebox
import customtkinter as ctk
from PIL import Image, ImageTk
from ultralytics import YOLO
from queue import Queue

# ── Tema e Configurações Globais ──────────────────────────────────────────────
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

MODEL_PATH = "yolov8n.pt"
CONF_THRESHOLD = 0.50
SKIP_SECONDS = 1          
FRAME_DISPLAY_SIZE = (854, 480)

# Otimizações de IA
BATCH_SIZE = 8       # Lote ótimo para CPU/GPU de entrada
FPS_TARGET = 2       # Quantos frames analisar por SEGUNDO DE VÍDEO (Ex: 2 significa analisar a cada 0.5s reais)

def seconds_to_hms(s):
    return str(timedelta(seconds=int(s)))

def ensure_model():
    if not os.path.exists(MODEL_PATH):
        return YOLO(MODEL_PATH)   
    return YOLO(MODEL_PATH)

# ══════════════════════════════════════════════════════════════════════════════
#  Janela de Seleção de ROI (Região de Interesse)
# ══════════════════════════════════════════════════════════════════════════════
class ROISelector(ctk.CTkToplevel):
    def __init__(self, parent, frame_bgr):
        super().__init__(parent)
        self.title("Desenhe a área de monitoramento (ROI)")
        self.resizable(False, False)
        self.grab_set()

        self.orig_h, self.orig_w = frame_bgr.shape[:2]

        disp_w, disp_h = FRAME_DISPLAY_SIZE
        scale = min(disp_w / self.orig_w, disp_h / self.orig_h)
        self.scale = scale
        show_w = int(self.orig_w * scale)
        show_h = int(self.orig_h * scale)

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb).resize((show_w, show_h), Image.LANCZOS)
        self.tk_img = ImageTk.PhotoImage(img)

        self.canvas = tk.Canvas(self, width=show_w, height=show_h, cursor="crosshair", bg="#000")
        self.canvas.pack()
        self.canvas.create_image(0, 0, anchor="nw", image=self.tk_img)

        lbl = ctk.CTkLabel(self, text="Clique e arraste para definir a área. Solte para confirmar.",
                           text_color="#aaa", font=("Segoe UI", 11))
        lbl.pack(pady=(4, 2))

        self.btn_confirm = ctk.CTkButton(self, text="✔  Confirmar ROI", command=self._confirm,
                                         fg_color="#1a7f3c", hover_color="#145c2c")
        self.btn_confirm.pack(pady=(0, 8))
        self.btn_confirm.configure(state="disabled")

        self.start_x = self.start_y = self.end_x = self.end_y = 0
        self.rect_id = None
        self.roi = None

        self.canvas.bind("<ButtonPress-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)

    def _on_press(self, e):
        self.start_x, self.start_y = e.x, e.y
        if self.rect_id:
            self.canvas.delete(self.rect_id)

    def _on_drag(self, e):
        if self.rect_id:
            self.canvas.delete(self.rect_id)
        self.rect_id = self.canvas.create_rectangle(
            self.start_x, self.start_y, e.x, e.y, outline="#ff4444", width=2, dash=(4, 4))

    def _on_release(self, e):
        self.end_x, self.end_y = e.x, e.y
        if abs(self.end_x - self.start_x) > 10 and abs(self.end_y - self.start_y) > 10:
            self.btn_confirm.configure(state="normal")
        if self.rect_id:
            self.canvas.delete(self.rect_id)
        self.rect_id = self.canvas.create_rectangle(
            self.start_x, self.start_y, self.end_x, self.end_y, outline="#00ff88", width=2)

    def _confirm(self):
        s = self.scale
        x1 = int(min(self.start_x, self.end_x) / s)
        y1 = int(min(self.start_y, self.end_y) / s)
        x2 = int(max(self.start_x, self.end_x) / s)
        y2 = int(max(self.start_y, self.end_y) / s)
        self.roi = (x1, y1, x2, y2)
        self.destroy()

# ══════════════════════════════════════════════════════════════════════════════
#  Arquitetura da Interface Gráfica
# ══════════════════════════════════════════════════════════════════════════════
class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("YOLO • Core Security Engine")
        self.geometry("1100x780")
        self.minsize(900, 650)
        self.configure(fg_color="#0d0d0d")

        # Estados de Controle
        self.video_path = None
        self.roi = None          
        self.model = None
        self.running = False
        self.events = []
        
        # Variáveis Throttling
        self._last_ui_update = 0
        self._current_frame_display = None
        self._current_dets_display = None

        self._build_ui()
        self._ui_update_loop() 

    # ── Construção do Layout ──────────────────────────────────────────────────
    def _build_ui(self):
        hdr = ctk.CTkFrame(self, fg_color="#111", corner_radius=0, height=56)
        hdr.pack(fill="x")
        ctk.CTkLabel(hdr, text="🎯  YOLO Forense • Análise Acelerada",
                     font=("Segoe UI", 18, "bold"), text_color="#00d4ff").pack(side="left", padx=20, pady=12)

        left = ctk.CTkFrame(self, width=280, fg_color="#141414", corner_radius=0)
        left.pack(side="left", fill="y", padx=0, pady=0)
        left.pack_propagate(False)
        self._build_controls(left)

        right = ctk.CTkFrame(self, fg_color="#0d0d0d", corner_radius=0)
        right.pack(side="right", fill="both", expand=True)
        self._build_right(right)

    def _build_controls(self, parent):
        PX = 16
        ctk.CTkLabel(parent, text="CONFIGURACOES", font=("Segoe UI", 11, "bold"), text_color="#555").pack(padx=PX, pady=(20, 2), anchor="w")

        self.lbl_video = ctk.CTkLabel(parent, text="Nenhum video selecionado", text_color="#888", font=("Segoe UI", 11), wraplength=240, justify="left")
        self.lbl_video.pack(padx=PX, pady=4, anchor="w")

        ctk.CTkButton(parent, text="  Selecionar Video", command=self._select_video, fg_color="#1e3a5f", hover_color="#1a4f82").pack(padx=PX, pady=4, fill="x")
        ctk.CTkButton(parent, text="  Definir Area (ROI)", command=self._select_roi, fg_color="#3a1e5f", hover_color="#4f1a82").pack(padx=PX, pady=4, fill="x")

        self.lbl_roi = ctk.CTkLabel(parent, text="ROI: nao definida", text_color="#888", font=("Segoe UI", 10))
        self.lbl_roi.pack(padx=PX, pady=4, anchor="w")

        ctk.CTkLabel(parent, text="Confianca minima", text_color="#aaa", font=("Segoe UI", 11)).pack(padx=PX, pady=(14, 0), anchor="w")
        self.slider_conf = ctk.CTkSlider(parent, from_=0.2, to=0.95, number_of_steps=75, command=self._update_conf_label)
        self.slider_conf.set(CONF_THRESHOLD)
        self.slider_conf.pack(padx=PX, pady=4, fill="x")
        self.lbl_conf = ctk.CTkLabel(parent, text=f"{CONF_THRESHOLD:.0%}", text_color="#00d4ff", font=("Segoe UI", 12, "bold"))
        self.lbl_conf.pack(padx=PX, pady=2, anchor="w")

        ctk.CTkLabel(parent, text="Pular (s) apos deteccao", text_color="#aaa", font=("Segoe UI", 11)).pack(padx=PX, pady=(10, 0), anchor="w")
        self.slider_skip = ctk.CTkSlider(parent, from_=0, to=10, number_of_steps=20, command=self._update_skip_label)
        self.slider_skip.set(SKIP_SECONDS)
        self.slider_skip.pack(padx=PX, pady=4, fill="x")
        self.lbl_skip = ctk.CTkLabel(parent, text=f"{SKIP_SECONDS}s", text_color="#00d4ff", font=("Segoe UI", 12, "bold"))
        self.lbl_skip.pack(padx=PX, pady=2, anchor="w")

        ctk.CTkLabel(parent, text="CONTROLE DA ENGINE", font=("Segoe UI", 11, "bold"), text_color="#555").pack(padx=PX, pady=(20, 2), anchor="w")

        self.btn_start = ctk.CTkButton(parent, text="  Iniciar Varredura", command=self._start, fg_color="#1a7f3c", hover_color="#145c2c", font=("Segoe UI", 13, "bold"), height=42)
        self.btn_start.pack(padx=PX, pady=4, fill="x")

        self.btn_stop = ctk.CTkButton(parent, text="  Abortar", command=self._stop, fg_color="#7f1a1a", hover_color="#5c1414", font=("Segoe UI", 13, "bold"), height=42, state="disabled")
        self.btn_stop.pack(padx=PX, pady=4, fill="x")

        self.btn_export = ctk.CTkButton(parent, text="  Exportar Relatorio", command=self._export, fg_color="#e08f00", hover_color="#b87500", text_color="#fff", font=("Segoe UI", 12, "bold"), state="disabled")
        self.btn_export.pack(padx=PX, pady=(24, 6), fill="x")

        ctk.CTkLabel(parent, text="Progresso", text_color="#aaa", font=("Segoe UI", 11)).pack(padx=PX, pady=(16, 0), anchor="w")
        self.progress = ctk.CTkProgressBar(parent, height=12, progress_color="#00d4ff", fg_color="#1a1a2e")
        self.progress.set(0)
        self.progress.pack(padx=PX, pady=4, fill="x")
        self.lbl_progress = ctk.CTkLabel(parent, text="0%", text_color="#00d4ff", font=("Segoe UI", 11, "bold"))
        self.lbl_progress.pack(padx=PX, pady=2, anchor="w")

        self.lbl_status = ctk.CTkLabel(parent, text="Engine Pronta", text_color="#666", font=("Segoe UI", 10), wraplength=240, justify="left")
        self.lbl_status.pack(padx=PX, pady=4, anchor="w")

    def _build_right(self, parent):
        preview_frame = ctk.CTkFrame(parent, fg_color="#111", corner_radius=10)
        preview_frame.pack(fill="x", padx=12, pady=(12, 6))

        self.canvas_preview = tk.Canvas(preview_frame, width=FRAME_DISPLAY_SIZE[0], height=FRAME_DISPLAY_SIZE[1], bg="#000", highlightthickness=0)
        self.canvas_preview.pack(padx=4, pady=4)
        self._draw_placeholder()

        log_frame = ctk.CTkFrame(parent, fg_color="#111", corner_radius=10)
        log_frame.pack(fill="both", expand=True, padx=12, pady=(0, 12))

        top_row = ctk.CTkFrame(log_frame, fg_color="transparent")
        top_row.pack(fill="x", padx=10, pady=(8, 4))
        ctk.CTkLabel(top_row, text="📋  Log Forense", font=("Segoe UI", 13, "bold"), text_color="#00d4ff").pack(side="left")
        self.lbl_count = ctk.CTkLabel(top_row, text="0 eventos", text_color="#888", font=("Segoe UI", 11))
        self.lbl_count.pack(side="right")

        self.log_box = tk.Text(log_frame, bg="#0a0a0a", fg="#e0e0e0", font=("Consolas", 10), relief="flat", selectbackground="#1e3a5f", insertbackground="#fff", state="disabled", wrap="word")
        self.log_box.pack(fill="both", expand=True, padx=8, pady=(0, 8))

        self.log_box.tag_config("ts", foreground="#00d4ff")
        self.log_box.tag_config("alert", foreground="#ff4444", font=("Consolas", 10, "bold"))
        self.log_box.tag_config("info", foreground="#aaa")
        self.log_box.tag_config("ok", foreground="#00cc66")

        scroll = ctk.CTkScrollbar(log_frame, command=self.log_box.yview)
        scroll.pack(side="right", fill="y", padx=(0, 4), pady=(0, 8))
        self.log_box.configure(yscrollcommand=scroll.set)

    def _draw_placeholder(self):
        w, h = FRAME_DISPLAY_SIZE
        self.canvas_preview.create_rectangle(0, 0, w, h, fill="#0a0a0a", outline="")
        self.canvas_preview.create_text(w // 2, h // 2, text="[ SISTEMA EM ESPERA ]", fill="#333", font=("Segoe UI", 14, "bold"))

    def _update_conf_label(self, val):
        self.lbl_conf.configure(text=f"{float(val):.0%}")

    def _update_skip_label(self, val):
        self.lbl_skip.configure(text=f"{int(float(val))}s")

    def _log(self, tag, text):
        self.log_box.configure(state="normal")
        self.log_box.insert("end", text, tag)
        self.log_box.see("end")
        self.log_box.configure(state="disabled")

    # ── Callbacks de Configuração ─────────────────────────────────────────────
    def _select_video(self):
        path = filedialog.askopenfilename(
            parent=self, title="Selecionar vídeo alvo",
            filetypes=[("Vídeos", "*.mp4 *.avi *.mkv *.mov *.wmv *.flv *.ts"), ("Todos", "*.*")])
        if path:
            self.video_path = path
            self.lbl_video.configure(text=os.path.basename(path), text_color="#ccc")
            self._log("info", f"Arquivo indexado: {os.path.basename(path)}\n")
            self._show_first_frame()

    def _show_first_frame(self):
        cap = cv2.VideoCapture(self.video_path)
        ret, frame = cap.read()
        cap.release()
        
        if not ret:
            temp_path = os.path.join(os.path.dirname(self.video_path), "temp_ff.jpg")
            subprocess.run(f'ffmpeg -y -i "{self.video_path}" -vframes 1 "{temp_path}"', shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if os.path.exists(temp_path):
                frame = cv2.imread(temp_path)
                os.remove(temp_path)
        
        if frame is not None:
            self._current_frame_display = frame
            self._current_dets_display = None

    def _select_roi(self):
        if not self.video_path:
            messagebox.showwarning("Atenção", "Selecione um vídeo.", parent=self)
            return
        
        if self._current_frame_display is None:
            self._show_first_frame()
            
        if self._current_frame_display is None:
            messagebox.showerror("Erro", "Falha de decodificação no primeiro frame.", parent=self)
            return

        dlg = ROISelector(self, self._current_frame_display)
        self.wait_window(dlg)
        
        if dlg.roi:
            self.roi = dlg.roi
            x1, y1, x2, y2 = self.roi
            self.lbl_roi.configure(text=f"ZONA SETADA: ({x1},{y1}) → ({x2},{y2})", text_color="#00d4ff")
            self._log("ok", f"Zona de restrição definida.\n")
            self._last_ui_update = 0 

    # ── Loop de Renderização Desacoplado (UI Throttling) ──────────────────────
    def _ui_update_loop(self):
        if self._current_frame_display is not None and time.time() - self._last_ui_update > 0.05:
            vis = self._current_frame_display.copy()
            if self.roi:
                x1, y1, x2, y2 = self.roi
                overlay = vis.copy()
                cv2.rectangle(overlay, (0, 0), (vis.shape[1], vis.shape[0]), (0, 0, 0), -1)
                cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 0, 0), -1)
                cv2.addWeighted(overlay, 0.35, vis, 0.65, 0, vis)
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 136), 2)
                cv2.putText(vis, "MONITORAMENTO ATIVO", (x1 + 4, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 136), 1)

            if self._current_dets_display:
                for (bx1, by1, bx2, by2, conf) in self._current_dets_display:
                    cv2.rectangle(vis, (bx1, by1), (bx2, by2), (0, 50, 255), 2)
                    cv2.putText(vis, f"PESSOA {conf:.0%}", (bx1, by1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 100, 255), 2)

            dw, dh = FRAME_DISPLAY_SIZE
            rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(rgb).resize((dw, dh), Image.LANCZOS)
            self._tk_photo = ImageTk.PhotoImage(img)
            self.canvas_preview.create_image(0, 0, anchor="nw", image=self._tk_photo)
            self._last_ui_update = time.time()

        self.after(50, self._ui_update_loop)

    # ── Controle da Engine ────────────────────────────────────────────────────
    def _start(self):
        if not self.video_path or not self.roi:
            messagebox.showwarning("Atenção", "Vídeo e Zona de restrição são obrigatórios.", parent=self)
            return

        self.running = True
        self.events = []
        self.btn_start.configure(state="disabled")
        self.btn_stop.configure(state="normal")
        self.btn_export.configure(state="disabled")
        self.progress.set(0)
        self.lbl_count.configure(text="0 eventos")
        self.log_box.configure(state="normal")
        self.log_box.delete("1.0", "end")
        self.log_box.configure(state="disabled")

        threading.Thread(target=self._core_engine_thread, daemon=True).start()

    def _stop(self):
        self.running = False
        self.lbl_status.configure(text="Sinal de Aborto enviado...")

    # ── OTIMIZAÇÃO I: Leitor de Vídeo por Salto Seguro (Correção Tela Cinza) ──
    def _video_reader_worker(self, target_path, frame_queue, step_frames):
        """Worker assíncrono com leitura fantasma (grab) para preservar o codec H.264"""
        cap = cv2.VideoCapture(target_path)
        current_idx = 0
        
        while cap.isOpened() and self.running:
            # 1. Avanço Fantasma: Avança pacotes sem decodificar as cores
            for _ in range(step_frames - 1):
                cap.grab()
                current_idx += 1
                
            # 2. Leitura Real: Puxa o frame completo e nítido
            ret, frame = cap.read()
            if not ret: 
                break
                
            current_idx += 1
            
            # 3. Proteção de RAM
            while frame_queue.qsize() > 64 and self.running:
                time.sleep(0.01)
                
            frame_queue.put((current_idx, frame))
            
        cap.release()
        frame_queue.put((None, None)) 

    # ── OTIMIZAÇÃO II: Motor de Inferência (Core) ─────────────────────────────
    def _core_engine_thread(self):
        temp_video_path = None

        try:
            self._log("info", "[SISTEMA] Avaliando integridade do arquivo...\n")
            test_cap = cv2.VideoCapture(self.video_path)
            is_readable = test_cap.isOpened()
            if is_readable:
                ret, _ = test_cap.read()
                is_readable = ret
            test_cap.release()

            target_video = self.video_path

            if not is_readable:
                self._log("alert", "[SISTEMA] Criptografia de CFTV detectada. Executando Bypass...\n")
                temp_video_path = os.path.join(os.path.dirname(self.video_path), "buffer_decodificado.mp4")
                
                cmd = f'ffmpeg -y -i "{self.video_path}" -c:v copy -an "{temp_video_path}"'
                result = subprocess.run(cmd, shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                
                if result.returncode == 0 and os.path.exists(temp_video_path):
                    target_video = temp_video_path
                    self._log("ok", "[SISTEMA] Fluxo de vídeo liberado para a Engine.\n")
                else:
                    raise Exception("Falha crítica no FFmpeg. O executável está na pasta?")

            self._log("info", "[ENGINE] Alocando IA na memória...\n")
            if self.model is None:
                self.model = ensure_model()
            self._log("ok", "[ENGINE] YOLOv8 Operacional.\n")

            conf_thresh = float(self.slider_conf.get())
            skip_secs = int(float(self.slider_skip.get()))
            x1, y1, x2, y2 = self.roi

            meta_cap = cv2.VideoCapture(target_video)
            fps = meta_cap.get(cv2.CAP_PROP_FPS) or 25
            total_frames = int(meta_cap.get(cv2.CAP_PROP_FRAME_COUNT))
            meta_cap.release()

            output_dir = os.path.join(os.path.dirname(self.video_path), "evidencias_yolo")
            os.makedirs(output_dir, exist_ok=True)

            step_frames = int(fps / FPS_TARGET) if fps > FPS_TARGET else 1
            if step_frames < 1: step_frames = 1

            last_alert_frame = -999999
            
            frame_queue = Queue(maxsize=128)
            reader_thread = threading.Thread(
                target=self._video_reader_worker, 
                args=(target_video, frame_queue, step_frames), 
                daemon=True
            )
            reader_thread.start()

            batch_frames = []
            batch_indices = []
            batch_crops = []

            while self.running:
                try:
                    f_idx, frame = frame_queue.get(timeout=3)
                except:
                    break 
                    
                if f_idx is None: 
                    break 

                roi_crop = frame[y1:y2, x1:x2]
                if roi_crop.size == 0: continue

                batch_frames.append(frame)
                batch_indices.append(f_idx)
                batch_crops.append(roi_crop)

                if len(batch_crops) == BATCH_SIZE or frame_queue.qsize() == 0:
                    
                    pct = batch_indices[-1] / max(total_frames, 1)
                    ts_str = seconds_to_hms(batch_indices[-1] / fps)
                    self.after(0, lambda p=pct, s=ts_str: self._update_progress(p, s))

                    results = self.model(batch_crops, verbose=False, classes=[0])

                    for i, res in enumerate(results):
                        curr_f_idx = batch_indices[i]
                        orig_frame = batch_frames[i]
                        curr_ts = seconds_to_hms(curr_f_idx / fps)

                        dets_abs = []
                        max_conf = 0.0
                        person_detected = False

                        for box in res.boxes:
                            c = float(box.conf[0])
                            if c >= conf_thresh:
                                person_detected = True
                                max_conf = max(max_conf, c)
                                bx1, by1, bx2, by2 = map(int, box.xyxy[0])
                                dets_abs.append((bx1 + x1, by1 + y1, bx2 + x1, by2 + y1, c))

                        self._current_frame_display = orig_frame
                        self._current_dets_display = dets_abs if person_detected else None

                        if person_detected and (curr_f_idx - last_alert_frame) > (fps * skip_secs):
                            last_alert_frame = curr_f_idx
                            evt = {
                                "frame": curr_f_idx,
                                "timestamp": curr_ts,
                                "confidence": round(max_conf, 2),
                                "detections": len(dets_abs),
                            }
                            self.events.append(evt)

                            safe_ts = curr_ts.replace(":", "-")
                            img_path = os.path.join(output_dir, f"flagrante_{curr_ts}_{curr_f_idx}.jpg".replace(":", ""))
                            
                            vis_save = orig_frame.copy()
                            for (bx1, by1, bx2, by2, cf) in dets_abs:
                                cv2.rectangle(vis_save, (bx1, by1), (bx2, by2), (0, 50, 255), 2)
                            cv2.rectangle(vis_save, (x1, y1), (x2, y2), (0, 255, 136), 2)
                            cv2.imwrite(img_path, vis_save)

                            count = len(self.events)
                            self.after(0, lambda e=evt, c=count: self._append_log(e, c))

                    batch_frames.clear()
                    batch_indices.clear()
                    batch_crops.clear()

            self.running = False
            reader_thread.join(timeout=1)

            if temp_video_path and os.path.exists(temp_video_path):
                os.remove(temp_video_path)

            self.after(0, self._conclude_analysis)

        except Exception as ex:
            self.running = False
            if temp_video_path and os.path.exists(temp_video_path):
                try: os.remove(temp_video_path)
                except: pass
            self.after(0, lambda: messagebox.showerror("Falha na Engine", str(ex), parent=self))
            self.after(0, self._reset_controls)

    # ── Handlers da Interface ─────────────────────────────────────────────────
    def _update_progress(self, pct, ts):
        self.progress.set(pct)
        self.lbl_progress.configure(text=f"{pct:.0%}")
        self.lbl_status.configure(text=f"Tempo Analisado: {ts}")

    def _append_log(self, evt, count):
        self._log("ts", f"[{evt['timestamp']}] ")
        self._log("alert", f"⚠ INTRUSÃO  ")
        self._log("info", f"Confiabilidade: {evt['confidence']:.0%} | Frame: {evt['frame']}\n")
        self.lbl_count.configure(text=f"{count} registro(s)")

    def _conclude_analysis(self):
        self.progress.set(1.0)
        self.lbl_progress.configure(text="100%")
        n = len(self.events)
        
        if n == 0:
            self._log("ok", f"\n✔ Varredura finalizada. Área limpa.\n")
        else:
            self._log("ok", f"\n✔ Varredura finalizada. {n} eventos catalogados.\n")
            
        self.lbl_status.configure(text="Engine em Repouso")
        self._reset_controls()
        if n > 0:
            self.btn_export.configure(state="normal") 

    def _reset_controls(self):
        self.btn_start.configure(state="normal")
        self.btn_stop.configure(state="disabled")
        self.running = False

    # ── Exportação ────────────────────────────────────────────────────────────
    def _export(self):
        if not self.events:
            return
            
        path = filedialog.asksaveasfilename(
            parent=self,
            defaultextension=".csv",
            filetypes=[("Planilha CSV", "*.csv"), ("Relatório de Texto", "*.txt")],
            title="Exportar Dados Forenses"
        )
        if not path: return

        try:
            if path.endswith(".csv"):
                with open(path, "w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=["timestamp", "frame", "confidence", "detections"], delimiter=';')
                    w.writerow({"timestamp": "Tempo no Vídeo", "frame": "Nº do Frame", "confidence": "Confiança da IA", "detections": "Pessoas na Área"})
                    for e in self.events:
                        w.writerow({
                            "timestamp": e["timestamp"],
                            "frame": e["frame"],
                            "confidence": f"{int(e['confidence'] * 100)}%",
                            "detections": e["detections"]
                        })
            else:
                with open(path, "w", encoding="utf-8") as f:
                    f.write("="*50 + "\n")
                    f.write("      RELATÓRIO DE VARREDURA FORENSE\n")
                    f.write("="*50 + "\n\n")
                    for e in self.events:
                        f.write(f"⏰ Horário Identificado: [{e['timestamp']}]\n")
                        f.write(f"   ► ID do Frame: {e['frame']}\n")
                        f.write(f"   ► Confiança do Padrão Humano: {int(e['confidence'] * 100)}%\n")
                        f.write(f"   ► Alvos na zona de restrição: {e['detections']}\n")
                        f.write("-" * 50 + "\n")

            messagebox.showinfo("Sucesso", f"Log exportado com sucesso para:\n{path}", parent=self)
        except Exception as e:
            messagebox.showerror("Erro de I/O", f"Falha ao escrever no disco:\n{str(e)}", parent=self)

if __name__ == "__main__":
    app = App()
    app.mainloop()