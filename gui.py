import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np

# Import stałych fizycznych z istniejącego modułu
from wave_packets.constants import C, EPS0, MU0, LAMBDA0, K0, OMEGA0

class SimulationGUI:
    def __init__(self, on_run_callback=None):
        self.root = tk.Tk()
        self.root.title("Panel Sterowania Parametrami Symulacji EM")
        self.root.geometry("540x720")
        self.root.resizable(False, False)
        
        self.on_run_callback = on_run_callback

        # Słownik do przechowywania aktualnych wartości parametrów
        self.params = {
            "theta_deg": 30.0,     # Kąt nachylenia wektora k (suwak)
            "sigma_um": 4.0,       # Szerokość przestrzenna sigma [um] (suwak)
            "tau_fs": 10.0,        # Czas trwania tau [fs] (suwak)
            "amp1": 1.0,           # Amplituda pakietu 1
            "amp2": 1.0,           # Amplituda pakietu 2
            "phase1_deg": 0.0,     # Faza fali 1 [deg]
            "phase2_deg": 0.0,     # Faza fali 2 [deg]
            "grid_size": 100,      # Rozdzielczość siatki NxN
            "x_max_um": 10.0,      # Obszar przestrzenny X [um]
            "z_max_um": 10.0,      # Obszar przestrzenny Z [um]
        }

        self._build_ui()

    def _build_ui(self):
        main_frame = ttk.Frame(self.root, padding="15")
        main_frame.pack(fill=tk.BOTH, expand=True)

        # Title
        title_lbl = ttk.Label(
            main_frame, 
            text="KONFIGURATOR PAKIETÓW FALOWYCH", 
            font=("Helvetica", 12, "bold")
        )
        title_lbl.pack(pady=(0, 10))

        # --- SEKCJA 1: STAŁE FIZYCZNE (TYLKO DO ODCZYTU) ---
        constants_frame = ttk.LabelFrame(main_frame, text=" Stałe Fizyczne (Niezmienne) ", padding="10")
        constants_frame.pack(fill=tk.X, pady=5)

        const_info = (
            f"c = {C:.3e} m/s   |   ε₀ = {EPS0:.3e} F/m\n"
            f"μ₀ = {MU0:.3e} H/m |   λ₀ = {LAMBDA0*1e9:.1f} nm"
        )
        const_label = ttk.Label(constants_frame, text=const_info, foreground="gray")
        const_label.pack()

        # --- SEKCJA 2: SUWAKI (KLUCZOWE PARAMETRY) ---
        sliders_frame = ttk.LabelFrame(main_frame, text=" Parametry Dynamiczne (Suwaki) ", padding="10")
        sliders_frame.pack(fill=tk.X, pady=10)

        # 1. Suwak: Kąt theta
        self.theta_var = tk.DoubleVar(value=self.params["theta_deg"])
        self._create_slider(
            sliders_frame, 
            label="Kąt przecina wiązek θ [°]:", 
            var=self.theta_var, 
            from_=0.0, to=180.0, 
            fmt="{:.1f}°"
        )

        # 2. Suwak: Sigma (szerokość przestrzenna)
        self.sigma_var = tk.DoubleVar(value=self.params["sigma_um"])
        self._create_slider(
            sliders_frame, 
            label="Szerokość pakietu σ [μm]:", 
            var=self.sigma_var, 
            from_=0.0, to=20.0, 
            fmt="{:.2f} μm"
        )

        # 3. Suwak: Tau (szerokość czasowa)
        self.tau_var = tk.DoubleVar(value=self.params["tau_fs"])
        self._create_slider(
            sliders_frame, 
            label="Czas trwania impulsu τ [fs]:", 
            var=self.tau_var, 
            from_=0.0, to=50.0, 
            fmt="{:.1f} fs"
        )

        # --- SEKCJA 3: EDYTOWALNE ZMIENNE NUMERYCZNE ---
        entries_frame = ttk.LabelFrame(main_frame, text=" Pozostałe Zmienne Symulacji ", padding="10")
        entries_frame.pack(fill=tk.X, pady=5)

        self.entries = {}
        fields = [
            ("Amplituda Pakietu 1 (E01):", "amp1", "1.0"),
            ("Amplituda Pakietu 2 (E02):", "amp2", "1.0"),
            ("Faza początkowa 1 [°]:", "phase1_deg", "0.0"),
            ("Faza początkowa 2 [°]:", "phase2_deg", "0.0"),
            ("Rozdzielczość siatki N x N:", "grid_size", "100"),
            ("Rozmiar obszaru X_MAX [μm]:", "x_max_um", "10.0"),
            ("Rozmiar obszaru Z_MAX [μm]:", "z_max_um", "10.0"),
        ]

        for idx, (label_text, key, default_val) in enumerate(fields):
            lbl = ttk.Label(entries_frame, text=label_text)
            lbl.grid(row=idx, column=0, sticky=tk.W, pady=2)
            
            ent = ttk.Entry(entries_frame, width=12)
            ent.insert(0, str(self.params[key]))
            ent.grid(row=idx, column=1, sticky=tk.E, pady=2, padx=(10, 0))
            self.entries[key] = ent

        entries_frame.columnconfigure(1, weight=1)

        # --- SEKCJA 4: PRZYCISKI AKCJI ---
        btn_frame = ttk.Frame(main_frame, padding="10")
        btn_frame.pack(fill=tk.X, pady=10)

        run_btn = ttk.Button(btn_frame, text="Uruchom Symulację", command=self._on_submit)
        run_btn.pack(side=tk.RIGHT, padx=5)

        cancel_btn = ttk.Button(btn_frame, text="Zamknij", command=self.root.destroy)
        cancel_btn.pack(side=tk.RIGHT, padx=5)

    def _create_slider(self, parent, label, var, from_, to, fmt):
        frame = ttk.Frame(parent)
        frame.pack(fill=tk.X, pady=4)

        lbl = ttk.Label(frame, text=label, width=26, anchor=tk.W)
        lbl.pack(side=tk.LEFT)

        val_lbl = ttk.Label(frame, text=fmt.format(var.get()), width=10, anchor=tk.E)
        val_lbl.pack(side=tk.RIGHT)

        def update_val_lbl(val):
            val_lbl.config(text=fmt.format(float(val)))

        slider = ttk.Scale(
            frame, 
            from_=from_, 
            to=to, 
            variable=var, 
            orient=tk.HORIZONTAL,
            command=update_val_lbl
        )
        slider.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)

    def _on_submit(self):
        try:
            # Pobranie wartości z suwaków
            self.params["theta_deg"] = float(self.theta_var.get())
            self.params["sigma_um"] = float(self.sigma_var.get())
            self.params["tau_fs"] = float(self.tau_var.get())

            # Pobranie wartości z pól tekstowych
            for key, entry in self.entries.items():
                val = float(entry.get())
                if key == "grid_size":
                    val = int(val)
                self.params[key] = val

            if self.on_run_callback:
                self.on_run_callback(self.params)
            else:
                messagebox.showinfo("Sukces", "Parametry zostały zaktualizowane!")

        except ValueError as e:
            messagebox.showerror("Błąd danych", f"Nieprawidłowa wartość w polach numerycznych:\n{e}")

    def show(self):
        self.root.mainloop()

# Do testowania samodzielnego modułu gui.py
if __name__ == "__main__":
    def print_params(p):
        print("Wprowadzone parametry:", p)

    gui = SimulationGUI(on_run_callback=print_params)
    gui.show()
