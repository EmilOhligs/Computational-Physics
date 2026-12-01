---
title: "Exercise 7: LU-Zerlegung"
subtitle: "Computational Physics, WS 2026/27 · Antworten"
author: "Emil Ohligs"
date: "25.11.2026"
lang: de
geometry: "a4paper, margin=2.4cm"
fontsize: 11pt
linestretch: 1.12
header-includes: |
  \usepackage{parskip}
  \usepackage{float}
  \floatplacement{figure}{H}
  \usepackage{caption}
  \captionsetup{font=small, labelfont=bf, skip=4pt}
  \setlength{\parskip}{0.55em}
---

**Unterlagen.** Aufgabe 1: Notebook `07_lu_decomposition.ipynb` (alle Checks bestanden) und die Funktionen daraus unverändert in `my_lu.py`. Aufgabe 2: schnelle Varianten in `lu_fast.py`, Messungen und Abbildungen in `experiments.py` (`python experiments.py 2c` rechnet nur Teil 2c), alle Messwerte in `results.json`. 26 Tests in `test_lu.py`. Aufgabe 2 ist mit KI-Hilfe entstanden.

**Messung.** Mac, NumPy 2.2 und SciPy 1.15 mit Accelerate. Je Punkt ein Aufwärmlauf, dann das Minimum aus mehreren Läufen. Testmatrizen: gleichverteilt in $[-1, 1]$ plus $N$ auf der Diagonale, fester Seed.

# 1 LU von Hand (ohne KI)

Code und Ausgaben aus dem Notebook.

## 1a) Rückwärtssubstitution

```python
def back_subst(U, y):
    """Solve U x = y for an upper triangular matrix U."""
    n = len(y)
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):          # i = n-1, n-2, ..., 0
        x[i] = (y[i] - U[i,i:] @ x[i:]) / U[i,i]
    return x
```

Check bestanden: „back_subst“.

## 1b) LU-Zerlegung ohne Pivotisierung

Die beiden Zeilenoperationen des Vorlesungsbeispiels:

```python
# row operation k = 0, i = 2
L[2,0] = U[2,0] / U[0,0]
for j in range(3):
    U[2,j] -= L[2,0] * U[0,j]
# row operation k = 1, i = 2
L[2,1] = U[2,1] / U[1,1]
for j in range(3):
    U[2,j] -= L[2,1] * U[1,j]
```

Allgemeine Version:

```python
def lu_nopivot(A):
    """LU decomposition A = L U without pivoting."""
    n = A.shape[0]
    U = np.array(A, dtype=float)     # a float copy of A, it becomes U  (why float?)
    L = np.eye(n)
    for k in range(n - 1):           # pivot column k  (one step of the lecture)
        for i in range(k + 1, n):    # rows below the pivot
            L[i,k] = U[i,k] / U[k,k]
            for j in range(n):
                U[i,j] -= L[i,k] * U[k,j]
    return L, U
```

Checks bestanden: „lecture example: L“, „lecture example: U“, „lecture example: x = (5, -6, 3)“, „6x6 matrix: L U = A“, „4x4 system, compared with np.linalg.solve“. Vorlesungsbeispiel: $x = (5, -6, 3)$.

## 1c) Wo es schiefgeht

*Antidiagonalmatrix.* Ausgabe im Notebook: `nan` und `inf` in $L$ und $U$, dazu die Warnungen „divide by zero“ und „invalid value“ in der Zeile `L[i,k] = U[i,k] / U[k,k]`.

*$\varepsilon$-System.* Ausgabe im Notebook, ohne Warnung:
$$L = \begin{bmatrix}1&0\\10^{20}&1\end{bmatrix},\quad U = \begin{bmatrix}10^{-20}&1\\0&-10^{20}\end{bmatrix},\quad x = (0,\ 1)\ \text{ statt }\ (1,\ 1).$$

## 1d) Gauß-Elimination mit Zeilentausch

Vorgegebenes `gauss_solve_pivot` ausgeführt: Antidiagonalmatrix $x = (4, 3, 2, 1)$, $\varepsilon$-System $x = (1, 1)$. Alle Checks bestanden.

*Besprechung (von Hand hergeleitet).* Die Reihenfolge der Gleichungen spielt eine Rolle, um eine Division durch fast null zu verhindern.

# 2 Experimente

## 2a) Skalierung

![Links: Zeit der LU-Zerlegung über $N$ (eigene Versionen und SciPy). Rechts: Zeit des Lösens mit gegebenem $L$, $U$. Die Steigungen sind für `lu_nopivot` über alle $N$ angepasst, sonst über die drei größten $N$.](scaling_2ab.png){width=100%}

**Welche Steigungen erwartet man?**
Die Zerlegung kostet $\sim \frac{2}{3}N^3$ Operationen, also Steigung 3. Das Lösen mit gegebenem $L$, $U$ kostet $\sim 2N^2$, also Steigung 2.

**Welche kommen heraus?**

| | erwartet | gemessen |
|:--|--:|--:|
| `lu_nopivot`, $N = 20 \dots 200$ | 3 | **3,01** |
| `lu_factor`, $N = 2000 \dots 5000$ | 3 | **2,88** |
| `lu_solve_nopivot`, $N = 1000 \dots 2000$ | 2 | **1,36** |
| `lu_solve`, $N = 2000 \dots 5000$ | 2 | **2,21** |

- `lu_nopivot` trifft 3 genau: Jede Operation ist ein Python-Schritt, dessen Kosten nicht von $N$ abhängen. Meine innere Schleife läuft über alle $j = 0 \dots N-1$ (auch die schon eliminierten Spalten), das sind $\frac{1}{2}N^3$ statt $\frac{1}{3}N^3$ Durchläufe, also Faktor 1,5 im Vorfaktor und gleiche Steigung.
- `lu_factor` nähert sich 3 erst für große $N$; zwischen $N = 100$ und $200$ ist die Steigung nur 1,7, dort zählen Aufruf und Verwaltung noch mit.
- `lu_solve_nopivot` hat $N$ Python-Schritte mit je einem schnellen Skalarprodukt. Bis $N = 2000$ überwiegt noch der lineare Teil.
- `lu_solve` ist keine glatte Gerade, der Fit über drei Punkte ist unsicher. Lokale Steigungen: 2,0 ($500 \to 1000$), 2,6 ($1000 \to 2000$), 2,5 ($2000 \to 3500$), 1,7 ($3500 \to 5000$). Über 2 liegt sie dort, wo die Matrix von 8 MB auf 98 MB wächst und vermutlich aus dem Cache fällt (nicht getrennt gemessen).

**Wie viel schneller ist SciPy?**
Zerlegung: Faktor **4030** bei $N = 100$ und **9640** bei $N = 200$ (0,98 s gegen 0,10 ms). Lösen: Faktor 28 bei $N = 100$ und 24 bei $N = 200$. Der Vergleich ist sogar unfair für SciPy, denn `lu_factor` pivotiert zusätzlich.

## 2b) Schnellerer Code

Drei Stufen, alle in `lu_fast.py`:

- `lu_rows`: die $j$-Schleife wird eine Zeilenoperation `U[i, k:] -= L[i, k] * U[k, k:]`.
- `lu_outer`: $i$- und $j$-Schleife werden ein Rang-1-Update des Restblocks, `U[k+1:, k:] -= np.outer(L[k+1:, k], U[k, k:])`.
- `lu_block`: 64 Spalten auf einmal. Diagonalblock mit `lu_outer`, die beiden Randblöcke mit `solve_triangular`, der Rest mit einem Matrixprodukt $U_{22} \leftarrow U_{22} - L_{21}U_{12}$.

**Sind $L$ und $U$ unverändert?** Ja, bei $N = 200$ ist die größte Abweichung zu `lu_nopivot`: `lu_rows` und `lu_outer` 0 in $L$ und $4{,}5\cdot10^{-18}$ in $U$; `lu_block` $1{,}0\cdot10^{-17}$ in $L$ und $2{,}6\cdot10^{-13}$ in $U$ (Einträge bis etwa 200, also relativ $\sim 10^{-15}$).

| | $t(N{=}200)$ | Gewinn | Steigung |
|:--|--:|--:|--:|
| `lu_nopivot` | 983 ms | 1 | 3,01 |
| `lu_rows` | 23,0 ms | 43 | 2,18 (bis $N = 1000$) |
| `lu_outer` | 4,19 ms | 235 | 3,14 (bis $N = 2000$) |
| `lu_block` | 1,23 ms | 797 | 2,91 (bis $N = 5000$) |

**Ändert sich die Steigung oder nur der Vorfaktor?**
Asymptotisch **nur der Vorfaktor**: Die Zahl der Operationen ist immer $\propto N^3$, sie laufen nur in C und BLAS statt in Python. Im gemessenen Bereich sieht die Steigung trotzdem anders aus:

- `lu_rows` macht $N^2/2$ NumPy-Aufrufe mit fester Aufrufzeit ($\sim 1\,\mu$s). Solange diese Zeit größer ist als die Arbeit in der Zeile, sieht man $N^2$: gemessen 2,18.
- `lu_outer` hat nur $N$ Aufrufe, die Steigung ist 3 und etwas mehr (3,14). Das passt dazu, dass der Restblock bei jedem Schritt komplett durch den Speicher läuft.
- `lu_block` rechnet fast alles in Matrixprodukten und bleibt bei $N = 5000$ nur Faktor 2,7 hinter SciPy.

## 2c) Einmal zerlegen, oft lösen

![Links: Zeit über $k$ für $N = 1000$. Rechts: Speedup von „einmal `lu_factor`, $k$-mal `lu_solve`“ gegenüber $k$-mal `np.linalg.solve` für drei $N$.](many_rhs_2c.png){width=100%}

**Was ist schneller, um wie viel, warum?**
Einmal zerlegen. Für $N = 1000$, $k = 100$: **39 ms statt 564 ms, Faktor 14**. Schon ab $k = 2$ lohnt es sich (1,8-fach), bei $k = 1$ sind beide etwa gleich teuer (Speedup 0,8 bis 1,3). `np.linalg.solve` zerlegt jedes Mal neu.

**Wie hängen die Kosten von $N$ und $k$ ab?**
$$T_{\rm solve} \approx k\,\tfrac{2}{3}N^3, \qquad T_{\rm LU} \approx \tfrac{2}{3}N^3 + k\,2N^2 .$$
Der Gewinn wächst mit $k$ und sättigt nach der Operationenzahl für $k \gg N/3$ bei $N/3$. Gemessen bei $k = 100$: 13 ($N = 500$), 14 ($N = 1000$), 26 ($N = 2000$). Dass er unter der Formel bleibt (77 für $N = 1000$), liegt an der Rechengeschwindigkeit: `lu_factor` schafft etwa 120 GFlop/s (überwiegend Matrixprodukte), `lu_solve` nur etwa 6 GFlop/s (aus $T_{\rm LU}$ bei $N = 1000$, also 0,34 ms pro rechter Seite gegen 5,6 ms für `np.linalg.solve`). Damit liegt die gemessene Grenze für $N = 1000$ bei etwa 16. Naheliegender Grund, nicht gemessen: Beim Lösen wird jedes Matrixelement nur einmal benutzt, der Speicher begrenzt.

## 2d) Warum Pivotisierung?

![Maximaler Fehler von $x$ über $\varepsilon$ für `lu_nopivot` und `gauss_solve_pivot`, dazu $\varepsilon_{\rm mach}/\varepsilon$.](pivoting_2d.png){width=78%}

**Ab welchem $\varepsilon$ ist das Ergebnis unbrauchbar?**
Ab **$\varepsilon \approx 10^{-16}$** ist der Fehler 1, also 100 %: bei $\varepsilon = 10^{-16}$ ist $x_0 = 2{,}22$ (Fehler 1,22), bei $\varepsilon \le 10^{-17}$ ist $x = (0, 1)$ statt $(1, 1)$. Genauigkeit geht schon vorher verloren: $5\cdot10^{-9}$ bei $\varepsilon = 10^{-8}$, $8\cdot10^{-4}$ bei $10^{-14}$ und $10^{-15}$. Mit Pivotisierung ist der Fehler für alle $\varepsilon$ höchstens $2{,}2\cdot10^{-16}$ (Maschinengenauigkeit).

**Verlauf des Fehlers.**
Ohne Pivot ist $l_{10} = 1/\varepsilon$ und $u_{11} = 1 - 1/\varepsilon$. $x_1$ wird auf $\varepsilon_{\rm mach}$ genau, dann folgt $x_0 = (1 - x_1)/\varepsilon$. Der Rundungsfehler von $x_1$ wird durch $\varepsilon$ geteilt, daher wächst der Fehler wie $\varepsilon_{\rm mach}/\varepsilon$ (gestrichelt, im Bild bei 1 gekappt). Bis $10^{-15}$ ist das eine obere Schranke, die Messung liegt um Faktor 4 bis 275 darunter. Die Plateaus sind kein Zufall: $x_1$ liegt auf dem Raster $2^{-53}$, und $\varepsilon\,2^{53} = 9{,}007$ bzw. $90{,}07$ für $10^{-15}$ und $10^{-14}$ wird auf 9 bzw. 90 gerundet, beide Male relativ $8\cdot10^{-4}$. Bei $\varepsilon = 10^{-16}$ geht in $1 - 1/\varepsilon$ die 1 verloren, in $2 - 1/\varepsilon$ die 2 noch nicht: $x_1 = 1 - 2{,}2\cdot10^{-16}$, $x_0 = 2{,}22$. Ab $10^{-17}$ gehen beide verloren, also $x_1 = 1$ und $x_0 = 0$. Mit Zeilentausch ist der Faktor $l = \varepsilon$ klein, nichts geht verloren.
