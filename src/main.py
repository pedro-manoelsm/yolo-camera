import os
import sys
import cv2
import threading
import tkinter as tk
from tkinter import filedialog, messagebox
import customtkinter as ctk
from ultralytics import YOLO
import time
from datetime import timedelta
from PIL import Image, ImageTk
import csv
import subprocess  # Adicionado para rodar o FFmpeg

# ── Tema ──────────────────────────────────────────────────────────────────────
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

MODEL_PATH = "yolov8n.pt"
CONF_THRESHOLD = 0.50
SKIP_SECONDS = 1          # Após detecção, pula N segundos para evitar duplicatas
FRAME_DISPLAY_SIZE = (854, 480)


def seconds_to_hms(s):
    return str(timedelta(seconds=int(s)))


def ensure_model():
    """Baixa o modelo se não existir localmente."""
    if not os.path.exists(MODEL_PATH):
        return YOLO(MODEL_PATH)   # ultralytics baixa automaticamente
    return YOLO(MODEL_PATH)


# ══════════════════════════════════════════════════════════════════════════════
#  Janela de seleção de ROI
# ══════════════════════════════════════════════════════════════════════════════
class ROISelector(ctk.CTkToplevel):
    """Abre o primeiro frame do vídeo e deixa o usuário desenhar a ROI."""

    def __init__(self, parent, frame_bgr):
        super().__init__(parent)
        self.title("Desenhe a área de monitoramento (ROI)")
        self.resizable(False, False)
        self.grab_set()

        self.orig_h, self.orig_w = frame_bgr.shape[:2]

        # Redimensiona para caber na tela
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
            self.start_x, self.start_y, e.x, e.y,
            outline="#ff4444", width=2, dash=(4, 4))

    def _on_release(self, e):
        self.end_x, self.end_y = e.x, e.y
        if abs(self.end_x - self.start_x) > 10 and abs(self.end_y - self.start_y) > 10:
            self.btn_confirm.configure(state="normal")
        if self.rect_id:
            self.canvas.delete(self.rect_id)
        self.rect_id = self.canvas.create_rectangle(
            self.start_x, self.start_y, self.end_x, self.end_y,
            outline="#00ff88", width=2)

    def _confirm(self):
        s = self.scale
        x1 = int(min(self.start_x, self.end_x) / s)
        y1 = int(min(self.start_y, self.end_y) / s)
        x2 = int(max(self.start_x, self.end_x) / s)
        y2 = int(max(self.start_y, self.end_y) / s)
        self.roi = (x1, y1, x2, y2)
        self.destroy()


# ══════════════════════════════════════════════════════════════════════════════
#  App Principal
# ══════════════════════════════════════════════════════════════════════════════
class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("YOLO • Monitoramento de Área")
        self.geometry("1100x780")
        self.minsize(900, 650)
        self.configure(fg_color="#0d0d0d")

        self.video_path = None
        self.roi = None          # (x1, y1, x2, y2) coords originais
        self.model = None
        self.running = False
        self.events = []         # lista de dicts com eventos detectados

        self._build_ui()

    # ── Layout ────────────────────────────────────────────────────────────────
    def _build_ui(self):
        # Cabeçalho
        hdr = ctk.CTkFrame(self, fg_color="#111", corner_radius=0, height=56)
        hdr.pack(fill="x")
        ctk.CTkLabel(hdr, text="🎯  YOLO Detector de Presença em Área",
                     font=("Segoe UI", 18, "bold"), text_color="#00d4ff").pack(side="left", padx=20, pady=12)

        # Painel esquerdo (controles)
        left = ctk.CTkFrame(self, width=280, fg_color="#141414", corner_radius=0)
        left.pack(side="left", fill="y", padx=0, pady=0)
        left.pack_propagate(False)
        self._build_controls(left)

        # Painel direito (preview + log)
        right = ctk.CTkFrame(self, fg_color="#0d0d0d", corner_radius=0)
        right.pack(side="right", fill="both", expand=True)
        self._build_right(right)

    def _build_controls(self, parent):
        PX = 16

        ctk.CTkLabel(parent, text="CONFIGURACOES", font=("Segoe UI", 11, "bold"),
                     text_color="#555").pack(padx=PX, pady=(20, 2), anchor="w")

        # Video
        self.lbl_video = ctk.CTkLabel(parent, text="Nenhum video selecionado",
                                       text_color="#888", font=("Segoe UI", 11),
                                       wraplength=240, justify="left")
        self.lbl_video.pack(padx=PX, pady=4, anchor="w")

        ctk.CTkButton(parent, text="  Selecionar Video",
                      command=self._select_video,
                      fg_color="#1e3a5f", hover_color="#1a4f82").pack(padx=PX, pady=4, fill="x")

        ctk.CTkButton(parent, text="  Definir Area (ROI)",
                      command=self._select_roi,
                      fg_color="#3a1e5f", hover_color="#4f1a82").pack(padx=PX, pady=4, fill="x")

        self.lbl_roi = ctk.CTkLabel(parent, text="ROI: nao definida",
                                    text_color="#888", font=("Segoe UI", 10))
        self.lbl_roi.pack(padx=PX, pady=4, anchor="w")

        ctk.CTkLabel(parent, text="Confianca minima", text_color="#aaa",
                     font=("Segoe UI", 11)).pack(padx=PX, pady=(14, 0), anchor="w")
        self.slider_conf = ctk.CTkSlider(parent, from_=0.2, to=0.95, number_of_steps=75,
                                         command=self._update_conf_label)
        self.slider_conf.set(CONF_THRESHOLD)
        self.slider_conf.pack(padx=PX, pady=4, fill="x")
        self.lbl_conf = ctk.CTkLabel(parent, text=f"{CONF_THRESHOLD:.0%}",
                                      text_color="#00d4ff", font=("Segoe UI", 12, "bold"))
        self.lbl_conf.pack(padx=PX, pady=2, anchor="w")

        ctk.CTkLabel(parent, text="Pular (s) apos deteccao", text_color="#aaa",
                     font=("Segoe UI", 11)).pack(padx=PX, pady=(10, 0), anchor="w")
        self.slider_skip = ctk.CTkSlider(parent, from_=0, to=10, number_of_steps=20,
                                         command=self._update_skip_label)
        self.slider_skip.set(SKIP_SECONDS)
        self.slider_skip.pack(padx=PX, pady=4, fill="x")
        self.lbl_skip = ctk.CTkLabel(parent, text=f"{SKIP_SECONDS}s",
                                      text_color="#00d4ff", font=("Segoe UI", 12, "bold"))
        self.lbl_skip.pack(padx=PX, pady=2, anchor="w")

        ctk.CTkLabel(parent, text="ACAO", font=("Segoe UI", 11, "bold"),
                     text_color="#555").pack(padx=PX, pady=(20, 2), anchor="w")

        self.btn_start = ctk.CTkButton(parent, text="  Iniciar Analise",
                                        command=self._start,
                                        fg_color="#1a7f3c", hover_color="#145c2c",
                                        font=("Segoe UI", 13, "bold"), height=42)
        self.btn_start.pack(padx=PX, pady=4, fill="x")

        self.btn_stop = ctk.CTkButton(parent, text="  Parar",
                                       command=self._stop,
                                       fg_color="#7f1a1a", hover_color="#5c1414",
                                       font=("Segoe UI", 13, "bold"), height=42,
                                       state="disabled")
        self.btn_stop.pack(padx=PX, pady=4, fill="x")

        self.btn_export = ctk.CTkButton(parent, text="  Exportar Relatorio",
                                         command=self._export,
                                         fg_color="#2a2a2a", hover_color="#333",
                                         state="disabled")
        self.btn_export.pack(padx=PX, pady=(24, 6), fill="x")

        # Progresso
        ctk.CTkLabel(parent, text="Progresso", text_color="#aaa",
                     font=("Segoe UI", 11)).pack(padx=PX, pady=(16, 0), anchor="w")
        self.progress = ctk.CTkProgressBar(parent, height=12,
                                            progress_color="#00d4ff", fg_color="#1a1a2e")
        self.progress.set(0)
        self.progress.pack(padx=PX, pady=4, fill="x")
        self.lbl_progress = ctk.CTkLabel(parent, text="0%", text_color="#00d4ff",
                                          font=("Segoe UI", 11, "bold"))
        self.lbl_progress.pack(padx=PX, pady=2, anchor="w")

        self.lbl_status = ctk.CTkLabel(parent, text="Aguardando...",
                                        text_color="#666", font=("Segoe UI", 10),
                                        wraplength=240, justify="left")
        self.lbl_status.pack(padx=PX, pady=4, anchor="w")

    def _build_right(self, parent):
        # Preview
        preview_frame = ctk.CTkFrame(parent, fg_color="#111", corner_radius=10)
        preview_frame.pack(fill="x", padx=12, pady=(12, 6))

        self.canvas_preview = tk.Canvas(preview_frame, width=FRAME_DISPLAY_SIZE[0],
                                         height=FRAME_DISPLAY_SIZE[1],
                                         bg="#000", highlightthickness=0)
        self.canvas_preview.pack(padx=4, pady=4)
        self._draw_placeholder()

        # Log de eventos
        log_frame = ctk.CTkFrame(parent, fg_color="#111", corner_radius=10)
        log_frame.pack(fill="both", expand=True, padx=12, pady=(0, 12))

        top_row = ctk.CTkFrame(log_frame, fg_color="transparent")
        top_row.pack(fill="x", padx=10, pady=(8, 4))
        ctk.CTkLabel(top_row, text="📋  Eventos Detectados",
                     font=("Segoe UI", 13, "bold"), text_color="#00d4ff").pack(side="left")
        self.lbl_count = ctk.CTkLabel(top_row, text="0 eventos",
                                       text_color="#888", font=("Segoe UI", 11))
        self.lbl_count.pack(side="right")

        self.log_box = tk.Text(log_frame, bg="#0a0a0a", fg="#e0e0e0",
                               font=("Consolas", 10), relief="flat",
                               selectbackground="#1e3a5f", insertbackground="#fff",
                               state="disabled", wrap="word")
        self.log_box.pack(fill="both", expand=True, padx=8, pady=(0, 8))

        # Tags de cor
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
        self.canvas_preview.create_text(w // 2, h // 2,
                                         text="Selecione um vídeo e defina a ROI",
                                         fill="#333", font=("Segoe UI", 14))

    # ── Callbacks controles ───────────────────────────────────────────────────
    def _update_conf_label(self, val):
        self.lbl_conf.configure(text=f"{float(val):.0%}")

    def _update_skip_label(self, val):
        self.lbl_skip.configure(text=f"{int(float(val))}s")

    def _select_video(self):
        path = filedialog.askopenfilename(
            title="Selecionar vídeo",
            filetypes=[("Vídeos", "*.mp4 *.avi *.mkv *.mov *.wmv *.flv *.ts"), ("Todos", "*.*")])
        if path:
            self.video_path = path
            self.lbl_video.configure(text=os.path.basename(path), text_color="#ccc")
            self._log("info", f"Vídeo: {os.path.basename(path)}\n")
            self._show_first_frame()

    def _show_first_frame(self):
        # Tenta ler o primeiro frame. Se for vídeo travado do iVMS, usamos FFmpeg temporário para extrair o frame inicial
        cap = cv2.VideoCapture(self.video_path)
        ret, frame = cap.read()
        cap.release()
        
        if not ret:
            # Tenta um bypass rápido para ler o primeiro frame de um arquivo travado do iVMS
            temp_frame_path = os.path.join(os.path.dirname(self.video_path), "temp_first_frame.jpg")
            comando = f'ffmpeg -y -i "{self.video_path}" -vframes 1 "{temp_frame_path}"'
            subprocess.run(comando, shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if os.path.exists(temp_frame_path):
                frame = cv2.imread(temp_frame_path)
                os.remove(temp_frame_path)
                if frame is not None:
                    self._update_preview(frame, roi=self.roi)
                    return
        if ret:
            self._update_preview(frame, roi=self.roi)

    def _select_roi(self):
        if not self.video_path:
            messagebox.showwarning("Atenção", "Selecione um vídeo primeiro.")
            return
        
        # Lógica idêntica ao show_first_frame para garantir leitura da imagem da ROI
        cap = cv2.VideoCapture(self.video_path)
        ret, frame = cap.read()
        cap.release()
        
        if not ret:
            temp_frame_path = os.path.join(os.path.dirname(self.video_path), "temp_first_frame.jpg")
            comando = f'ffmpeg -y -i "{self.video_path}" -vframes 1 "{temp_frame_path}"'
            subprocess.run(comando, shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if os.path.exists(temp_frame_path):
                frame = cv2.imread(temp_frame_path)
                os.remove(temp_frame_path)
        
        if frame is None:
            messagebox.showerror("Erro", "Não foi possível ler o vídeo para definir a ROI.")
            return

        dlg = ROISelector(self, frame)
        self.wait_window(dlg)
        if dlg.roi:
            self.roi = dlg.roi
            x1, y1, x2, y2 = self.roi
            self.lbl_roi.configure(text=f"ROI: ({x1},{y1}) → ({x2},{y2})", text_color="#00d4ff")
            self._log("ok", f"ROI definida: ({x1},{y1}) → ({x2},{y2})\n")
            self._update_preview(frame, roi=self.roi)

    # ── Preview ───────────────────────────────────────────────────────────────
    def _update_preview(self, frame_bgr, roi=None, detections=None):
        """Desenha o frame no canvas, com ROI e bounding boxes opcionais."""
        vis = frame_bgr.copy()
        if roi:
            x1, y1, x2, y2 = roi
            overlay = vis.copy()
            cv2.rectangle(overlay, (0, 0), (vis.shape[1], vis.shape[0]), (0, 0, 0), -1)
            cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.35, vis, 0.65, 0, vis)
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 136), 2)
            cv2.putText(vis, "AREA MONITORADA", (x1 + 4, y1 - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 136), 1)

        if detections:
            for (bx1, by1, bx2, by2, conf) in detections:
                cv2.rectangle(vis, (bx1, by1), (bx2, by2), (0, 50, 255), 2)
                cv2.putText(vis, f"PESSOA {conf:.0%}", (bx1, by1 - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 100, 255), 2)

        dw, dh = FRAME_DISPLAY_SIZE
        rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb).resize((dw, dh), Image.LANCZOS)
        self._tk_photo = ImageTk.PhotoImage(img)
        self.canvas_preview.create_image(0, 0, anchor="nw", image=self._tk_photo)

    # ── Log ───────────────────────────────────────────────────────────────────
    def _log(self, tag, text):
        self.log_box.configure(state="normal")
        self.log_box.insert("end", text, tag)
        self.log_box.see("end")
        self.log_box.configure(state="disabled")

    # ── Análise ───────────────────────────────────────────────────────────────
    def _start(self):
        if not self.video_path:
            messagebox.showwarning("Atenção", "Selecione um vídeo.")
            return
        if not self.roi:
            messagebox.showwarning("Atenção", "Defina a área de monitoramento (ROI).")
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

        t = threading.Thread(target=self._analysis_thread, daemon=True)
        t.start()

    def _stop(self):
        self.running = False
        self.lbl_status.configure(text="Parando...")

    def _analysis_thread(self):
        video_temp_criado = False
        target_video_path = self.video_path

        try:
            # ====== INTEGRADO: BYPASS AUTOMÁTICO DE SEGURANÇA DO iVMS ======
            self._log("info", "🔬 Verificando integridade do arquivo de vídeo...\n")
            test_cap = cv2.VideoCapture(self.video_path)
            can_read = test_cap.isOpened()
            if can_read:
                ret_test, _ = test_cap.read()
                if not ret_test:
                    can_read = False
            test_cap.release()

            if not can_read:
                self._log("info", "🔒 Detetada codificação proprietária do iVMS. Removendo travas...\n")
                dir_nome = os.path.dirname(self.video_path)
                base_nome = "clean_" + os.path.basename(self.video_path)
                target_video_path = os.path.join(dir_nome, base_nome)

                # Comando FFmpeg para reconstruir o índice e descriptografar o fluxo
                comando = f'ffmpeg -y -i "{self.video_path}" -c:v copy -an "{target_video_path}"'
                res = subprocess.run(comando, shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                
                if res.returncode == 0 and os.path.exists(target_video_path):
                    video_temp_criado = True
                    self._log("ok", "🔓 Vídeo descriptografado e pronto para processamento!\n")
                else:
                    raise Exception("Falha ao descriptografar o vídeo usando o FFmpeg. O executável está na pasta?")
            # ==============================================================

            self._log("info", "⏳ Carregando modelo YOLO...\n")
            if self.model is None:
                self.model = ensure_model()
            self._log("ok", "✔ Modelo carregado!\n")

            conf_thresh = float(self.slider_conf.get())
            skip_secs = int(float(self.slider_skip.get()))
            x1r, y1r, x2r, y2r = self.roi

            cap = cv2.VideoCapture(target_video_path)
            fps = cap.get(cv2.CAP_PROP_FPS) or 25
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            output_dir = os.path.join(os.path.dirname(self.video_path), "yolo_alertas")
            os.makedirs(output_dir, exist_ok=True)

            last_event_frame = -999999
            SPEED = 8 # Fator de aceleração (8x mais rápido)

            while cap.isOpened() and self.running:
                frame_idx = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
                
                if frame_idx % SPEED != 0:
                    ret = cap.grab()
                    if not ret:
                        break
                    if frame_idx % 30 == 0:
                        pct = frame_idx / max(total_frames, 1)
                        ts_str = seconds_to_hms(frame_idx / fps)
                        self.after(0, lambda p=pct, s=ts_str: self._set_progress(p, s))
                    continue

                ret, frame = cap.read()
                if not ret:
                    break

                pct = frame_idx / max(total_frames, 1)
                ts_str = seconds_to_hms(frame_idx / fps)
                self.after(0, lambda p=pct, s=ts_str: self._set_progress(p, s))

                roi_crop = frame[y1r:y2r, x1r:x2r]
                if roi_crop.size == 0:
                    continue

                results = self.model(roi_crop, verbose=False, classes=[0])

                detections_abs = []
                person_found = False
                max_conf = 0.0

                for result in results:
                    for box in result.boxes:
                        conf = float(box.conf[0])
                        if conf < conf_thresh:
                            continue
                        person_found = True
                        if conf > max_conf:
                            max_conf = conf
                        bx1, by1, bx2, by2 = map(int, box.xyxy[0])
                        detections_abs.append((bx1 + x1r, by1 + y1r,
                                               bx2 + x1r, by2 + y1r, conf))

                dets = detections_abs if person_found else None
                self.after(0, lambda f=frame.copy(), d=dets: self._update_preview(f, self.roi, d))

                if person_found and (frame_idx - last_event_frame) > (fps * skip_secs):
                    last_event_frame = frame_idx
                    evt = {
                        "frame": frame_idx,
                        "timestamp": ts_str,
                        "confidence": max_conf,
                        "detections": len(detections_abs),
                    }
                    self.events.append(evt)

                    safe_ts = ts_str.replace(":", "-")
                    img_name = f"frame_{frame_idx}_{safe_ts}.jpg"
                    save_path = os.path.join(output_dir, img_name)
                    vis_save = frame.copy()
                    for (bx1, by1, bx2, by2, cf) in detections_abs:
                        cv2.rectangle(vis_save, (bx1, by1), (bx2, by2), (0, 50, 255), 2)
                    cv2.rectangle(vis_save, (x1r, y1r), (x2r, y2r), (0, 255, 136), 2)
                    cv2.imwrite(save_path, vis_save)

                    count = len(self.events)
                    self.after(0, lambda e=evt, c=count: self._add_event_to_log(e, c))

            cap.release()

            # Remove o arquivo temporário descriptografado para economizar armazenamento
            if video_temp_criado and os.path.exists(target_video_path):
                os.remove(target_video_path)

            if self.running:
                self.after(0, self._analysis_done)
            else:
                self.after(0, lambda: self._set_status("Análise interrompida."))
                self.after(0, self._reset_buttons)

        except Exception as ex:
            if video_temp_criado and os.path.exists(target_video_path):
                try: os.remove(target_video_path)
                except: pass
            self.after(0, lambda: messagebox.showerror("Erro", str(ex)))
            self.after(0, self._reset_buttons)

    def _set_progress(self, pct, ts):
        self.progress.set(pct)
        self.lbl_progress.configure(text=f"{pct:.0%}")
        self.lbl_status.configure(text=f"Processando: {ts}")

    def _set_status(self, text):
        self.lbl_status.configure(text=text)

    def _add_event_to_log(self, evt, count):
        self._log("ts", f"[{evt['timestamp']}] ")
        self._log("alert", f"⚠ PESSOA DETECTADA  ")
        self._log("info", f"conf={evt['confidence']:.0%}  frame={evt['frame']}\n")
        self.lbl_count.configure(text=f"{count} evento{'s' if count != 1 else ''}")

    def _analysis_done(self):
        self.progress.set(1.0)
        self.lbl_progress.configure(text="100%")
        n = len(self.events)
        self._log("ok", f"\n✔ Análise concluída! {n} evento(s) encontrado(s).\n")
        self._set_status(f"Concluído — {n} evento(s)")
        self._reset_buttons()
        if n:
            self.btn_export.configure(state="normal")

    def _reset_buttons(self):
        self.btn_start.configure(state="normal")
        self.btn_stop.configure(state="disabled")
        self.running = False

    # ── Exportar ──────────────────────────────────────────────────────────────
    def _export(self):
        if not self.events:
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV", "*.csv"), ("Texto", "*.txt")],
            title="Salvar relatório")
        if not path:
            return

        if path.endswith(".csv"):
            with open(path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=["frame", "timestamp", "confidence", "detections"])
                w.writeheader()
                w.writerows(self.events)
        else:
            with open(path, "w", encoding="utf-8") as f:
                f.write("=== RELATÓRIO DE DETECÇÃO DE PESSOAS ===\n\n")
                for e in self.events:
                    f.write(f"[{e['timestamp']}]  Frame {e['frame']}  "
                            f"Confiança: {e['confidence']:.0%}  "
                            f"Detecções: {e['detections']}\n")

        messagebox.showinfo("Exportado", f"Relatório salvo em:\n{path}")


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app = App()
    app.mainloop()