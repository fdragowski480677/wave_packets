# INSTRUKCJA UŻYTKOWNIKA – Symulator Pakietów Fal Elektromagnetycznych

## Spis treści
1. [Jak uruchomić](#1-jak-uruchomić)
2. [Architektura pakietu](#2-architektura-pakietu)
3. [Moduły rdzeniowe – szczegółowy opis](#3-moduly-rdzeniowe)
4. [Analizy – co pokazuje każdy wykres](#4-analizy)
5. [Interaktywne suwaki – jak działają](#5-suwaki)
6. [Fizyczne pojęcia w projekcie](#6-fizyka)

---

## 1. Jak uruchomić

```bash
cd d:\FDragowski\electromagnetic_waves\wave_packets
python main.py
```

Pojawi się menu tekstowe. Wpisz numer (1–8) lub `A` (wszystkie), a następnie `Enter`.  
Wykresy matplotlib otworzą się w osobnych oknach. Po zamknięciu okien wrócisz do menu.

---

## 2. Architektura pakietu

```
main.py              → menu; importuje i uruchamia moduły z examples/
constants.py         → stałe fizyczne (ε₀, μ₀, c, k₀, ω₀, domyślne rozmiary siatki)
wavepacket.py        → klasa PlaneWavePacket: pole E i B jednego pakietu
polarization.py      → klasa Polarization: wektory RCP/LCP/liniowy + parametry Stokesa
interference.py      → klasa Interference: superpozycja dowolnej liczby pakietów
analysis.py          → klasa SpaceTimeGrid: generowanie siatki 2D (x, z)
poynting.py          → klasa Poynting: wektor S, gęstość energii, natężenie
riemann_silberstein  → klasa RiemannSilberstein: wektor F, spin, helyczność
visualization.py     → klasa WaveVisualizer: wszystkie metody rysowania
examples/            → 8 skryptów demonstracyjnych z interaktywnymi suwakami
```

---

## 3. Moduły rdzeniowe

### `constants.py`
Centralne stałe. **Nigdy nie wpisuj wartości ε₀, c itp. ręcznie w skryptach** – zawsze importuj z tego pliku.

| Stała | Wartość | Opis |
|-------|---------|------|
| `EPS0` | 8.854×10⁻¹² F/m | Przenikalność elektryczna próżni |
| `MU0`  | 1.257×10⁻⁶ H/m | Przenikalność magnetyczna próżni |
| `C`    | 2.998×10⁸ m/s  | Prędkość światła |
| `K0`   | 9.926×10⁶ 1/m  | Moduł wektora falowego dla λ=632.8 nm |
| `OMEGA0` | 2.975×10¹⁵ rad/s | Częstość kołowa dla λ=632.8 nm |

---

### `wavepacket.py` – klasa `PlaneWavePacket`

**Co to jest:** Jeden gaussowski pakiet fali płaskiej. Opisuje krótki impuls laserowy.

**Parametry konstruktora:**

| Parametr | Typ | Opis |
|----------|-----|------|
| `k_vec` | array(3) | Wektor falowy [1/m]. Kierunek propagacji = k/|k|. Moduł |k| wyznacza ω = c|k|. |
| `polarization_vec` | array(3) complex | Wektor polaryzacji ê (może być zespolony: RCP/LCP). |
| `amplitude` | float | Amplituda E₀ [V/m]. Natężenie ∝ A². |
| `phase` | float | Stała faza φ [rad]. Przesuwa czoło fali. |
| `sigma` | float | Szerokość poprzeczna wiązki [m]. Mniejszy σ = węższy promień. |
| `tau` | float | Czas trwania impulsu [s]. Długość przestrzenna = c·τ. |
| `r0` | array(3) | Środek pakietu w t=0 [m]. |

**Metoda `envelope(r, t)`:**  
Oblicza gaussowską obwiednię. Wynik to liczba ∈ (0,1):
- w centrum pakietu → 1
- daleko od centrum → ~0

Centrum pakietu przesuwa się z prędkością c: `z_center(t) = z0 + c·t`

**Metoda `field(r, t)`:**  
Zwraca `(E, B)` – zespolone pola elektryczne i magnetyczne.  
Część fizyczna to `Re(E)` i `Re(B)`.  
`B = (k̂ × E) / c` – wynika z równań Maxwella dla fali płaskiej.

---

### `polarization.py` – klasa `Polarization`

**Metoda `build_basis(k_vec)`:**  
Buduje lokalny układ ortogonalny (e1, e2, k̂) dla dowolnego wektora k.  
e1 i e2 są wektorami poprzecznymi, prostopadłymi do kierunku propagacji.

**Metody fabryczne wektorów polaryzacji:**

| Metoda | Wzór | Wynik |
|--------|------|-------|
| `linear(k, alpha=0)` | cos(α)·e1 + sin(α)·e2 | Rzeczywisty wektor liniowy |
| `RCP(k)` | (e1 + i·e2)/√2 | Obrót zgodnie z zegarkiem (patrząc pod prąd) |
| `LCP(k)` | (e1 − i·e2)/√2 | Obrót przeciwnie do zegarku |
| `elliptic(k, alpha, beta)` | Ogólna kombinacja | Elipsa polaryzacji |

**Nowości w polaryzacji:**
- **Sfera Poyncaré**: Mapowanie stanu polaryzacji na sferę jednostkową (S1, S2, S3).
- **Rotacja wiązki (Vector Bundle Rotation)**: Możliwość obrotu całego pola wektorowego w przestrzeni wokół dowolnego wybranego wektora lokalnego przy użyciu wzoru Rodriguesa.

**Metoda `stokes_parameters(Ex, Ey)`:**  
Oblicza S0..S3 z lokalnych składowych Ex, Ey pola elektrycznego.  
Dla każdego punktu siatki zwraca inną wartość (lokalne parametry Stokesa).

---

### `interference.py` – klasa `Interference`

Zbiera listę obiektów `PlaneWavePacket` i liczy ich sumę:
```
E_total = E₁ + E₂ + ... + Eₙ
```
Działa to z dowolną liczbą pakietów (nie tylko dwoma).

**Metoda `field(r, t)`:**  
Zwraca `(E_total, B_total, F_total)` gdzie `F_total` to wektor Riemanna-Silbersteina.

---

### `analysis.py` – klasa `SpaceTimeGrid`

**Metoda `create_2d_xz_grid(x_max, z_max, size)`:**  
Tworzy siatkę 2D w płaszczyźnie Y=0.

- Wynik `r` ma kształt `(3, size, size)` – gotowy do podania do `field()`
- `X[i,j]` – współrzędna x i-tego węzła
- `Z[i,j]` – współrzędna z j-tego węzła (oś propagacji)

---

### `poynting.py` – klasa `Poynting`

| Metoda | Wzór | Wynik |
|--------|------|-------|
| `vector(E,B)` | ½·Re(E×B*)/μ₀ | Wektor Poyntinga S [W/m²] |
| `energy_density(E,B)` | ¼(ε₀\|E\|²+\|B\|²/μ₀) | Gęstość energii [J/m³] |
| `intensity(E,B)` | \|⟨S⟩\| | Natężenie promieniowania [W/m²] |
| `power(I,dx,dy)` | ΣI·dx·dy | Całkowita moc przez przekrój [W] |

---

### `riemann_silberstein.py` – klasa `RiemannSilberstein`

Wektor RS: `F = √(ε₀/2)·E + i·√(1/(2μ₀))·B`

| Metoda | Co liczy | Znaczenie fizyczne |
|--------|----------|--------------------|
| `vector(E,B)` | F | Zespolony wektor łączący E i B |
| `energy_density(F)` | \|F\|² | Całkowita gęstość energii EM |
| `momentum_density(F)` | −i/c·(F×F*) | Gęstość pędu pola EM |
| `spin_density(F,ω)` | Im(F*×F)/ω | Gęstość spinu optycznego (SAM) |
| `helicity(F,r,k)` | L·k̂ | Helyczność (rzut spinu na k) |

---

### `visualization.py` – klasa `WaveVisualizer`

Wszystkie metody rysowania. Przyjmuje siatki X, Z w metrach, ale wyświetla w μm.

| Metoda | Typ wykresu | Użycie |
|--------|-------------|--------|
| `plot_intensity` | pcolormesh (inferno) | Natężenie I, gęstość RS |
| `plot_phase` | pcolormesh (twilight) | Faza Ex, Ey |
| `plot_poynting` | streamplot | Linie S x-z |
| `plot_polarization_map` | LineCollection (elipsy) | Lokalne stany polaryzacji |
| `plot_stokes_maps` | 4x pcolormesh (seismic) | S0..S3 |
| `plot_3d_surface` | plot_surface (3D) | Profil natężenia |
| `plot_poincare_sphere` | scatter 3D na sferze | Stany polaryzacji |
| `plot_spin_density` | pcolormesh (PuOr) | SAM składowa z |

---

## 4. Analizy

### Analiza 1 & 2 – Pojedynczy pakiet Gaussowski
**Plik:** `single_packet.py`  
**Co pokazuje:**
- **Czoło fali** (okno 1): Mapa fazy arg(Ex) – prążki odpowiadają grzbietom fali. Odległość między prążkami = λ₀ = 632.8 nm (niewidoczna w skali μm, ale kolor wskazuje fazę).
- **Profil 3D** (okno 2): Powierzchnia I(x,z) – gaussowska bańka natężenia.

**Suwaki:**
- `t` → przesuwa pakiet wzdłuż z (propagacja z prędkością c)
- `σ` → zmiana szerokości wiązki: większy σ = szersza "bańka"
- `τ` → zmiana czasu trwania impulsu: mniejszy τ = krótszy/węższa bańka wzdłuż z

---

### Analiza 3 – Ewolucja czasowa pakietu
**Plik:** `gaussian_packet.py`  
**Co pokazuje:** Pakiet startuje z z = −5 μm i propaguje w górę. Przesuń `t` od 0 do ~80 fs, aby zobaczyć jak pakiet przemieszcza się przez obszar.

---

### Analiza 4 & 5 – Prążki interferencyjne
**Plik:** `two_plane_waves.py`  
**Co pokazuje:**
- Dwie fale o tej samej polaryzacji (y) schodzą się pod kątem ±θ.
- Prążki jasne/ciemne z okresem **Λ = λ₀ / (2·sin θ)**.
- Mała wartość θ → rzadkie, szerokie prążki. Duże θ → gęste prążki.

**Suwaki:** θ reguluje gęstość prążków, t przesuwa wzór interferencyjny.

---

### Analiza 6 – Superpozycja kolinearna RCP + LCP
**Plik:** `rcp_lcp_parallel.py`  
**Co pokazuje:** RCP + LCP przy tym samym k = polaryzacja **liniowa**. Elipsy polaryzacji wyglądają jak odcinki (linie) – to właśnie linia prosta na sferze Poincarégo (S3=0).

**Dlaczego brak prążków?** Obie wiązki idą w tym samym kierunku (k₁ = k₂), więc nie ma kąta pod którym mogłyby tworzyć prążki.

---

### Analiza 7 – Mapy Stokesa i Sfera Poincarégo
**Plik:** `polarization_texture.py`  
**Co pokazuje:**
- Cztery mapy S0..S3 w układzie 2×2.
- S0 = natężenie (jedno płaskie centrum + gaussowski opad)
- S1, S2 – zmiana znaku wzdłuż obszaru interferencji (granice C-line)
- S3 – dominacja LCP lub RCP lokalnie (tekstura polarna)

---

### Analiza 8 – Niekolinearne przecięcie RCP + LCP
**Plik:** `rcp_lcp_crossing.py`  
**Co pokazuje:**
- Dwie wiązki o ortogonalnej polaryzacji kołowej krzyżują się pod kątem θ.
- **Brak klasycznych prążków w natężeniu** – polaryzacje ortogonalne nie interferują w amplitudzie, ale tworzą "teksturę polaryzacji" (przestrzennie zmienną polaryzację).
- Fazy Ex i Ey – każda wiązka ma inny wektor falowy → różne wzory fazy.
- Suwak ω₂/ω₁ – przy wartości ≠ 1: różne częstotliwości, wzory quasi-periodyczne.

---

### Analiza 9 & 10 – Przepływ energii Poyntinga
**Plik:** `energy_flow.py`  
**Co pokazuje:**
- **Quiver (strzałki)** – lokalny kierunek przepływu energii S(x,z).
- Cyrkulacje/wiry w S wskazują miejsca lokalnego magazynowania energii.
- Gęstość RS jako tło (obszary dużej gęstości energii).

---

### Analiza Zaawansowana
**Plik:** `advanced_effects.py`  
**Co pokazuje:**
- **Okno 1:** Gęstość energii RS |F|² z nałożonymi liniami Poyntinga (streamlines).  
  Linie Poyntinga wyznaczają trajektorie transportu energii, włącznie z wirami.
- **Okno 2:** Gęstość spinu (SAM) – składowa z.  
  Czerwone obszary = dominuje LCP (lewy spin), fioletowe = RCP (prawy spin).
- **Okno 3:** Sfera Poincarégo – każdy punkt na sferze to stan polaryzacji z jednego węzła siatki. Bogaty układ punktów = przestrzennie zróżnicowana polaryzacja.

**8 suwaków:** t, θ, σ, τ, A1, A2, φ1, φ2 – pełna kontrola nad parametrami obu wiązek.

---

## 5. Suwaki – jak działają technicznie

Suwaki matplotlib (`Slider`) są umieszczone w dolnej części okna wykresu (przez `fig.subplots_adjust(bottom=...)`). Każdy suwak ma zarejestrowany callback `on_changed(update)`.

Funkcja `update(val)` przy każdej zmianie:
1. Pobiera aktualne wartości ze wszystkich suwaków (`sl.val`)
2. Przelicza pola elektromagnetyczne dla nowych parametrów
3. Aktualizuje dane istniejących obiektów matplotlib (bez zamykania okna):
   - `QuadMesh.set_array(new_data.ravel())` – dla map kolorów
   - `collections[0].set_segments(lines)` – dla LineCollection (elipsy)
   - `ax.clear(); ax.streamplot(...)` – dla streamplot (wymagane pełne przerysowanie)
4. Wywołuje `fig.canvas.draw_idle()` – wymusza przerysowanie bez blokowania GUI

---

## 6. Fizyczne pojęcia w projekcie

### Wektor Poyntinga S
Opisuje przepływ energii EM. Kierunek S = kierunek propagacji energii. Moduł |S| = gęstość mocy [W/m²]. Cyrkulacje w S (wiry) to obszary lokalnego obrotu energii (typowe dla wiązek kołowych).

### Parametry Stokesa
Kompletny opis stanu polaryzacji dla fali częściowo lub w pełni spolaryzowanej:
- S0 > 0 zawsze (natężenie)
- Dla fali w pełni spolaryzowanej: S0² = S1² + S2² + S3²
- Punkt na sferze Poincarégo = stan polaryzacji (bieguny = RCP i LCP, równik = liniowe)

### Wektor Riemanna-Silbersteina F
Unifikuje pola E i B w jeden zespolony 3-wektora. Ułatwia obliczenia spinu i helyczności. Moduł |F|² odpowiada gęstości energii EM.

### Spin optyczny (SAM)
Wewnętrzny moment pędu pola EM związany ze stanem polaryzacji. LCP niesie ℏ na foton, RCP niesie −ℏ. SAM_z > 0 = dominacja LCP w danym punkcie przestrzeni.

### Sfera Poincarégo
Geometryczna reprezentacja stanów polaryzacji na sferze o promieniu 1:
- Biegun N (S3=+1): LCP
- Biegun S (S3=−1): RCP
- Równik (S3=0): polaryzacja liniowa
- Inne punkty: eliptyczna

---

*Symulator oparty na modelu fali płaskiej z gaussowską obwiednią dla lasera He-Ne (λ=632.8 nm) w próżni.*
