"""
Główny skrypt uruchamiający zestaw analiz optyki falowej.
Uruchomienie: python main.py
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from wave_packets.gui import SimulationGUI

from wave_packets.examples import (
    single_packet,
    gaussian_packet,
    two_plane_waves,
    rcp_lcp_parallel,
    rcp_lcp_crossing,
    polarization_texture,
    energy_flow,
    advanced_effects
)

def run_custom_gui_simulation():
    def execute_simulation(custom_params):
        print("\n>>> URUCHAMIANIE SYMULACJI Z PARAMETRAMI Z GUI <<<")
        print(f"  * Kąt theta: {custom_params['theta_deg']}°")
        print(f"  * Sigma: {custom_params['sigma_um']} μm")
        print(f"  * Tau: {custom_params['tau_fs']} fs")
        
        # Wywołanie przykładowej analizy zaawansowanej z przekazanymi parametrami
        # (Można dostosować wybrany skrypt w examples)
        advanced_effects.run_with_params(custom_params)

    gui = SimulationGUI(on_run_callback=execute_simulation)
    gui.show()

def print_menu():
    print("\n" + "=" * 60)
    print("  SIMULATOR PAKIETÓW FAL ELEKTROMAGNETYCZNYCH (3D VECTOR FIELD)")
    print("=" * 60)
    print("  [1] Analiza 1 & 2 : Pojedynczy pakiet Gaussowski (2D / 3D / Faza)")
    print("  [2] Analiza Czasowa: Propagacja obwiedni w czasie")
    print("  [3] Analiza 3 & 4 : Prążki interferencyjne (fale niekolinearne)")
    print("  [4] Analiza 7a    : Superpozycja kolinearna RCP + LCP")
    print("  [5] Analiza 7b    : Przecięcie niekolinearne RCP + LCP")
    print("  [6] Analiza 8     : Mapowanie parametrów Stokesa (S0, S1, S2, S3)")
    print("  [7] Analiza 9 & 10: Przepływ energii Poyntinga i gęstość RS |F|^2")
    print("  [8] Analiza Zaawansowana: Sfera Poincarégo, Spin (SAM) i Backflow")
    print("  [9] Otwórz Interaktywny Panel GUI (Suwaki i Edycja Parametrów)")
    print("  [A] Uruchom WSZYSTKIE analizy po kolei [1-8]")
    print("  [0] Wyjście")
    print("=" * 60)

def main():
    while True:
        print_menu()
        choice = input("Wybierz opcję [0-8 / A]: ").strip().upper()
        
        if choice == '1':
            single_packet.run()
        elif choice == '2':
            gaussian_packet.run()
        elif choice == '3':
            two_plane_waves.run()
        elif choice == '4':
            rcp_lcp_parallel.run()
        elif choice == '5':
            rcp_lcp_crossing.run()
        elif choice == '6':
            polarization_texture.run()
        elif choice == '7':
            energy_flow.run()
        elif choice == '8':
            advanced_effects.run()
        elif choice == '9':
            run_custom_gui_simulation()
        elif choice == 'A':
            print("\n>>> URUCHAMIANIE PEŁNEJ SERII SIMULACJI <<<")
            single_packet.run()
            gaussian_packet.run()
            two_plane_waves.run()
            rcp_lcp_parallel.run()
            rcp_lcp_crossing.run()
            polarization_texture.run()
            energy_flow.run()
            advanced_effects.run()
        elif choice == '0':
            print("Zamykanie symulatora.")
            break
        else:
            print("Nieprawidłowy wybór, spróbuj ponownie.")

if __name__ == "__main__":
    main()
