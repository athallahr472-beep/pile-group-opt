# pile-group-opt

[![CI](https://github.com/athallahr472-beep/pile-group-opt/actions/workflows/ci.yml/badge.svg)](https://github.com/athallahr472-beep/pile-group-opt/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Column loads and soil data in, optimized pile foundation out.** Give P, Mx, My and a soil profile. The program returns the pile coordinates, diameter, number of piles, the length of each pile and the cap thickness. Topology optimization finds where the pile stiffness should go, and NSGA-II turns that into real layouts, regular or irregular, and trades concrete against load path and evenness.

[Bahasa Indonesia di bawah](#bahasa-indonesia)

![3D view of the search for a pile layout beside a blocked area](assets/blocked_area_3d.gif)

*A column beside an existing culvert (orange, no piles allowed there). Left: the whole foundation at true scale. Middle: the pile cap. Right: the designs found so far.*

## Quick start

```bash
git clone https://github.com/athallahr472-beep/pile-group-opt.git
cd pile-group-opt
pip install -r requirements.txt

# one load case
python -m pilegroup --P 2500 --Mx 200 --My 400 --soil examples/soil.csv --water-table 2

# ask for piles of different length in one group
python -m pilegroup --P 2500 --Mx 200 --My 400 --soil examples/soil.csv --water-table 2 --vary-lengths

# several load cases, blocked areas and other settings in one file
python -m pilegroup examples/blocked_area.json
```

A run takes about half a minute and writes `report.md`, `piles.csv` (coordinates and loads), `result.json` (every design on the front), `foundation_3d.html` (interactive 3D view) and the figures to `output/`.

**Soil data** is a CSV with one row per layer. Leave `cu` and `E` empty to estimate them from the SPT blow count N.

```csv
thickness,kind,gamma,N,cu,E
4,clay,16,4,,
6,clay,17,10,,
5,sand,18,18,,
```

**Units and signs:** kN, m, kPa. P is positive downward, +Mx loads the piles at +y and +My loads the piles at +x. Loads are service loads. Add `"ultimate"` cases to the JSON file for the cap design; otherwise service loads × 1.4 are used.

From Python:

```python
from pilegroup import LoadCase, SoilProfile, design

soil = SoilProfile.from_csv("examples/soil.csv", water_table=2.0)
result = design([LoadCase("DL+LL", P=2500, Mx=200, My=400)], soil, symmetry="none")
best = result.recommended
print(best.n, best.D, best.lengths, best.cap.h)
print(best.layout.xy)
```

## Results

All three examples use the same five service cases (P = 4200 to 5000 kN, moments up to 1800 kNm) and the same 35 m soil profile. "Regular grid" is the lightest grid with equal piles that passes all the same checks, found by trying every grid from 2 × 2 up to 20 piles.

| | Free site: grid | Free site: recommended | Different lengths: recommended | Blocked area: grid | Blocked area: recommended |
|---|---:|---:|---:|---:|---:|
| Piles | 9 | 9 | 6 | 9 | 9 |
| Diameter (m) | 0.4 | 0.4 | 0.5 | 0.4 | 0.4 |
| Length (m) | 24 | 24 | 4 × 27, 2 × 30 | 24 | 24 |
| Cap thickness (m) | 1.10 | 1.10 | 1.20 | 1.20 | 1.15 |
| Concrete (m³) | 37.7 | 39.1 | 45.9 | 41.8 | 41.2 |
| Load path length (m) | 1.02 | 1.09 | 1.05 | 1.23 | 1.17 |
| Peak / mean pile utilization | 2.12 | 1.87 | 1.60 | 1.99 | 1.79 |
| Settlement (mm) | 19.2 | 19.0 | 16.9 | 18.5 | 18.8 |

- On the **free site** the regular 3 × 3 grid is already the lightest design. The recommended layout spends 4 % more concrete to lower the peak-to-mean utilization by 12 %.
- With the **blocked area** the recommended layout is better on all three objectives: 1 % less concrete, a 5 % shorter load path and 10 % lower peak-to-mean utilization. The lightest irregular layout saves 7 % of concrete.
- **Different lengths** are possible in every run, up to three per group. On this soil the search keeps all piles at 24 m, where they just reach the dense sand. The example with different lengths (`examples/stepped_lengths.json`) therefore asks for at least two lengths. It uses 6 piles instead of 9 and the load is spread more evenly, but it needs 22 % more concrete than the grid.

![Plan and elevation with two pile lengths](assets/stepped_lengths_2d.png)

![Search with different pile lengths in 3D](assets/stepped_lengths_3d.gif)

![The same foundation in 3D](assets/stepped_lengths_3d.png)

![The same search in plan](assets/evolution.gif)

*The same search in plan. The number on each pile is its load as a percentage of the allowable load.*

![Regular grid and recommended layout beside the blocked area](assets/blocked_area_plan.png)

![The recommended foundation in 3D with pile length and cap thickness](assets/blocked_area_3d.png)

![Dimensioned plan and elevation](assets/blocked_area_2d.png)

Each run also writes `foundation_3d.html`, a page you can open offline to turn and zoom the foundation. Add `--gif` to save the 3D animation of the search.

![Four different layouts from the front](assets/blocked_area_options.png)

![Trade-off between concrete, evenness and load path](assets/pareto.png)

## How it works

1. **Pile capacity.** Shaft and base resistance for every diameter and length: API alpha method in clay, Meyerhof SPT method in sand. Head stiffness follows Randolph and Wroth (1978) for layered soil.
2. **Topology optimization.** The cap is a Mindlin plate on a field of pile springs. Each node has a pile density from 0 to 1, where 1 is the closest allowed spacing. SIMP with an optimality criteria update moves a fixed amount of pile stiffness to where it carries all load cases with the least compliance.
3. **First layouts.** Weighted Lloyd iterations turn the density field into separate piles. This is done for several sizes, and the best regular grid joins them in the first population.
4. **NSGA-II.** Coordinates, number of piles, diameter and the length of each pile change together. There are three objectives: concrete volume, load path length and peak-to-mean pile utilization (load / allowable load).
5. **Cap thickness.** Every layout gets the smallest thickness, in 50 mm steps, that passes column punching, pile punching, one-way shear and bending. The report names the check that sets it.
6. **Recommendation.** Among the designs within 10 % of the lightest one, the program takes the best balance of load path and evenness. The whole front is saved, so you can choose another one.

![Pile density and first positions](assets/field.png)

The load path length is the average distance from the column face to the piles, weighted by pile load:

$$e_{path} = \frac{\sum_i |N_i| \, r_i}{\sum_i |N_i|}$$

The peak-to-mean ratio uses pile reactions with pile-soil-pile interaction, because that is where an uneven group shows.

### Checks on every layout

| Check | Basis | Default |
|---|---|---|
| Pile compression and tension | rigid cap, each pile with its own stiffness | FS 2.5 and 3.0 |
| Concrete stress in the pile | share of fc | 0.25 fc |
| Block failure | perimeter and base of the group at the shortest pile, clay | FS 2.5 |
| Spacing and slenderness | | 3D and L/D ≤ 60 |
| Settlement and tilt | interaction factors | 25 mm and 1/500 |
| Cap: column punching with moment, pile punching, one-way shear, bending | ACI 318-14 | fc 30, fy 420 MPa |
| Blocked areas | pile edge outside the rectangle | none |

Every default can be changed in the `settings`, `pile` and `cap` parts of the JSON file. `"symmetry": "xy"` gives mirrored layouts. `"length_types"` is the largest number of different pile lengths (1 makes them all equal), `"length_types_min"` is the smallest, and `"lengths"` lists the lengths to choose from.

![Soil profile and pile capacity](assets/soil.png)

## Verification

| Test | Reference |
|---|---|
| Shaft and base capacity in clay | separate numerical integration by hand formula, within 0.5 % |
| Stiffness of a rigid pile | Randolph and Wroth closed form, within 2 % |
| Pile loads under P, Mx, My | N = P/n + M·x/Σx², exact |
| Piles of different length | statics of two rows; loads follow stiffness under pure axial load; equilibrium |
| Reactions with interaction | equilibrium; corner > edge > centre pile |
| Column punching and cap bending | hand calculation |
| Plate element | simply supported plate, 0.00406 q a⁴/D, within 1 % |
| NSGA-II | ZDT1 front, error below 0.05 |
| Final designs | spacing, capacity, blocked area and grid rounding checked again on every layout of the front |

**Does the topology step help?** I also ran the free-site example from random first positions, with the regular grid left out of both starts (4 seeds each). After 10 generations the lightest valid design averages 45.5 m³ from topology and 48.0 m³ from random positions. After 40 generations both are close to 43 m³. So the topology step gives a faster start, not a better final design. Neither start reached the 37.7 m³ of the regular grid in that short run, which is why the grid is part of the first population.

```bash
python -m unittest discover -s tests -v
python examples/run_benchmark.py      # regenerates all figures and numbers
```

## Limits

- This is a tool for **preliminary design**. An engineer must check the result against the local code and pile load tests.
- Lateral load, negative skin friction, liquefaction, seismic detailing and long-term consolidation are not covered.
- cu = 6N, E = 300 cu (clay) and E = 1000N (sand) are rough correlations. Enter measured values when you have them.
- The pile checks use a rigid cap on separate pile springs. With elastic interaction the highest pile load is 1.02 to 1.19 times the allowable load for the recommended designs, and 1.35 times for the free-site grid. The report shows this number.
- For piles of different length, the interaction uses an average radius of influence. The effect of one pile toe on a deeper neighbour is not modelled.
- The soil layers are horizontal. A bearing layer that slopes under the cap is not covered.
- Construction tolerance is not included. Add an extra moment for it, above all for groups of 3 or 4 piles.
- NSGA-II is a heuristic. Another seed can give another layout of similar quality.

## References

- Deb, K., Pratap, A., Agarwal, S., Meyarivan, T. (2002). A fast and elitist multiobjective genetic algorithm: NSGA-II. *IEEE Transactions on Evolutionary Computation*, 6(2).
- Randolph, M. F., Wroth, C. P. (1978). Analysis of deformation of vertically loaded piles. *Journal of the Geotechnical Engineering Division, ASCE*, 104(12).
- Meyerhof, G. G. (1976). Bearing capacity and settlement of pile foundations. *Journal of the Geotechnical Engineering Division, ASCE*, 102(3).
- Bendsøe, M. P., Sigmund, O. (2003). *Topology Optimization: Theory, Methods and Applications*. Springer.
- ACI 318-14. *Building Code Requirements for Structural Concrete*.
- API RP 2A-WSD. *Planning, Designing and Constructing Fixed Offshore Platforms*.

---

## Bahasa Indonesia

**Masukkan beban kolom dan data tanah, keluar desain pondasi tiang yang sudah dioptimasi.** Input-nya P, Mx, My, dan lapisan tanah. Hasilnya koordinat tiang, diameter, jumlah tiang, panjang tiap tiang, dan tebal pile cap. Topology optimization mencari lokasi kekakuan tiang yang paling efektif, lalu NSGA-II mengubahnya menjadi susunan nyata, teratur atau tidak, sambil menimbang volume beton, jalur beban, dan pemerataan beban.

```bash
pip install -r requirements.txt
python -m pilegroup --P 2500 --Mx 200 --My 400 --soil examples/soil.csv --water-table 2
python -m pilegroup examples/blocked_area.json
```

Satuan kN, m, kPa. P positif ke bawah, +Mx membebani tiang di +y, +My membebani tiang di +x. Beban yang dimasukkan adalah beban layan. Kolom `cu` dan `E` boleh kosong, nanti diperkirakan dari N-SPT.

**Hasil contoh:**
- Lahan bebas: grid 3 × 3 sudah paling ringan. Susunan yang disarankan memakai beton 4 % lebih banyak, tetapi rasio utilisasi puncak terhadap rata-rata turun 12 %.
- Ada area terlarang (gorong-gorong): beton 1 % lebih sedikit, jalur beban 5 % lebih pendek, dan rasio utilisasi puncak turun 10 %. Susunan tidak teratur yang paling ringan menghemat beton 7 %.
- Panjang berbeda: 4 tiang 27 m dan 2 tiang 30 m menggantikan 9 tiang 24 m. Beban lebih merata, tetapi beton 22 % lebih banyak daripada grid.

**Kedalaman tiang bervariasi:** tiap tiang boleh punya panjang sendiri, maksimal tiga macam per grup. Secara bawaan program hanya memakai panjang berbeda kalau menguntungkan. Pakai `--vary-lengths` untuk meminta minimal dua macam panjang, atau atur `length_types`, `length_types_min`, dan `lengths` di file JSON.

**Tebal pile cap dan gambar 3D:** tebal cap dihitung otomatis untuk setiap susunan, yaitu tebal terkecil per 5 cm yang lolos semua cek. Setiap hasil punya gambar 2D (denah dan tampak) dan 3D berukuran, serta halaman `foundation_3d.html` yang bisa diputar di browser tanpa internet. Tambahkan `--gif` untuk menyimpan animasi 3D proses optimasinya.

**Yang dicek:** tekan dan tarik tiang, keruntuhan blok, jarak dan kelangsingan tiang, penurunan dan kemiringan, punching kolom dengan momen, punching tiang, geser satu arah, lentur pile cap, dan area terlarang. Semua batas bisa diubah di file JSON.

**Batasan:** alat ini untuk desain awal. Lapisan tanah dianggap mendatar. Beban lateral, gesekan negatif, likuefaksi, detail gempa, konsolidasi jangka panjang, dan toleransi posisi tiang belum dihitung. Hasilnya tetap harus dicek terhadap peraturan yang berlaku dan uji beban tiang.

## License

[MIT](LICENSE) © 2026 Athallah Rafi
