# Four-Material Ultrafast Laser Micro-Pocketing Dataset

`e0_canonical_slots.csv` contains **792 standardized flat-bottomed test pockets** spanning **499 unique operating conditions** across four difficult-to-machine engineering materials fabricated on an in-house LIGHT CONVERSION PHAROS Yb:KGW ultrafast laser platform ($\lambda = 1030\,\text{nm}$, calibrated constant post-objective average power $P = 5.33\,\text{W}$, focal spot radius $w_0 = 4.0\,\mu\text{m}$) and characterized via Keyence VK-X3000 3D laser confocal microscopy.

## Summary by Material

| Material | Class | Main-window pockets (conds.) | Multi-pass pockets (conds.) | Total pockets | Depth range $d$ ($\mu\text{m}$) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **AlSiC** | Metal-matrix composite | 115 (107) | 93 (15) | 208 | 0.15–77.26 |
| **CFRP** | Carbon-fiber laminate | 127 (115) | 60 (10) | 187 | 0.06–186.11 |
| **SiC** | Covalent ceramic | 118 (111) | 79 (15) | 197 | 0.02–90.10 |
| **ZrO$_2$** | Oxide ceramic | 120 (111) | 80 (15) | 200 | 0.16–67.65 |
| **Total** | **4 materials** | **480 (444)** | **312 (55)** | **792** | **0.02–186.11** |

## Column Schema

| Column | Units / Values | Description |
| :--- | :--- | :--- |
| `material` | `AlSiC`, `CFRP`, `SiC`, `ZrO2` | Target engineering material |
| `block` | `design`, `ladder` | `design` = 5-factor main process window; `ladder` = multi-pass cumulative exposure campaign |
| `session`, `row_id`, `group_id`, `cond_id` | string / int | Experimental session and unique operating-condition identifiers (used for whole-condition holdout) |
| `tau_fs` | fs | Pulse duration $\tau \in [223, 6000]$ |
| `f_kHz` | kHz | Pulse repetition rate $f \in [2, 200]$ |
| `h_um` | $\mu\text{m}$ | Hatch spacing $h \in [2, 10]$ |
| `v_mm_s` | mm/s | Bidirectional raster scan speed $v \in [1, 200]$ |
| `N` | passes | Number of raster passes $N \in \{1,\dots,6\}$ |
| `depth_um` | $\mu\text{m}$ | Areal mean removal depth $d = \langle z_{\mathrm{ref}} - z \rangle$ over the sidewall-free central plateau ROI |
| `dx_um` | $\mu\text{m}$ | Along-track pulse pitch $\Delta x = v / f$ |
