import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wave_packets.examples import (
    single_packet,
    gaussian_packet,
    two_plane_waves,
    rcp_lcp_parallel,
    rcp_lcp_crossing,
    polarization_texture,
    energy_flow,
    advanced_effects,
)


def print_menu():
    print("\n" + "=" * 60)
    print("  SYMULATOR PAKIETOW FAL ELEKTROMAGNETYCZNYCH (3D VECTOR FIELD)")
    print("=" * 60)
    print("  [1] Analiza 1 & 2 : Pojedynczy pakiet Gaussowski (Czoło fali + Profil 3D)")
    print("  [2] Analiza 3     : Pakiet Gaussowski w ewolucji czasowej")
    print("  [3] Analiza 4 & 5 : Prązki interferencyjne (fale niekolinearne)")
    print("  [4] Analiza 6     : Superpozycja kolinearna RCP + LCP")
    print("  [5] Analiza 7     : Mapowanie parametrow Stokesa (S0, S1, S2, S3)")
    print("  [6] Analiza 8     : Przeciecie niekolinearne RCP + LCP")
    print("  [7] Analiza 9 &10 : Przeplyw energii Poyntinga i gestosc RS |F|^2")
    print("  [8] Analiza Zaaw. : Sfera Poincarego, Spin (SAM) i Linie Poyntinga")
    print("  [A] Uruchom WSZYSTKIE analizy po kolei [1-8]")
    print("  [0] Wyjscie")
    print("=" * 60)


def main():
    while True:
        print_menu()
        choice = input("Wybierz opcje [0-8 / A]: ").strip().upper()
        if choice == "1":
            single_packet.run()
        elif choice == "2":
            gaussian_packet.run()
        elif choice == "3":
            two_plane_waves.run()
        elif choice == "4":
            rcp_lcp_parallel.run()
        elif choice == "5":
            polarization_texture.run()
        elif choice == "6":
            rcp_lcp_crossing.run()
        elif choice == "7":
            energy_flow.run()
        elif choice == "8":
            advanced_effects.run()
        elif choice == "A":
            print("\n>>> URUCHAMIANIE PELNEJ SERII SIMULACJI <<<")
            single_packet.run()
            gaussian_packet.run()
            two_plane_waves.run()
            rcp_lcp_parallel.run()
            rcp_lcp_crossing.run()
            polarization_texture.run()
            energy_flow.run()
            advanced_effects.run()
        elif choice == "0":
            print("Zamykanie symulatora.")
            break
        else:
            print("Nieprawidlowy wybor, sprobuj ponownie.")


if __name__ == "__main__":
    main()
