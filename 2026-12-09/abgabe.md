---
title: "Exercise 9: Steepest Descent und CG"
subtitle: "Computational Physics, WS 2026/27 · Antworten"
author: "Emil Ohligs"
date: "09.12.2026"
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

**Unterlagen.** Aufgabe 1: Notebook `09_steepest_descent_cg.ipynb` mit den Antworten, die Funktionen daraus unverändert in `my_cg.py`. Aufgabe 2: Messungen und Abbildungen in `experiments.py` (`python experiments.py 2b` rechnet nur Teil 2b), alle Messwerte in `results.json`. 11 Tests in `test_experiments.py`. Aufgabe 2 ist mit KI-Hilfe entstanden.

**Testproblem** wie in Aufgabe 1d: Matrix der Vorlesung ($1$ auf der Diagonale, $-\frac12$ daneben), $f = 1$, $b_j = \frac12\Delta x^2$, Start $x = 0$, Abbruch bei $\|r\|/\|b\| < 10^{-8}$. NumPy 2.2, SciPy 1.15.

# 1 Steepest Descent und CG von Hand (ohne KI)

## 1a) Steepest Descent

```python
r = b - A @ x
alpha = r @ r / (r @ (A @ r))
x = x + alpha * r
```

Checks bestanden: „first step: x1 = (0.08, -0.61333)“, „converges to x* = (2, -2)“, „27 steps“. Skalarprodukt aufeinanderfolgender Schritte $\le 6\cdot10^{-16}$.

*Warum ist jeder Schritt senkrecht zum vorherigen?* Mit $\mathbf r^k = \mathbf b - A\mathbf x^k = -\nabla f(\mathbf x^k)$ und $\mathbf x^{k+1} = \mathbf x^k + \alpha_k\mathbf r^k$, wobei $\alpha_k$ die Funktion $f$ entlang $\mathbf r^k$ minimiert:
$$0 = \frac{\mathrm d}{\mathrm d\alpha} f(\mathbf x^k + \alpha\mathbf r^k)\Big|_{\alpha_k} = \nabla f(\mathbf x^{k+1})^\mathsf T\mathbf r^k = (A\mathbf x^{k+1} - \mathbf b)^\mathsf T\mathbf r^k = -(\mathbf r^{k+1})^\mathsf T\mathbf r^k .$$
Also $(\mathbf r^{k+1})^\mathsf T\mathbf r^k = 0$ und damit $(\mathbf x^{k+2} - \mathbf x^{k+1})^\mathsf T(\mathbf x^{k+1} - \mathbf x^k) = 0$. Gleichwertig: $\alpha_k = \frac{(\mathbf r^k)^\mathsf T\mathbf r^k}{(\mathbf r^k)^\mathsf T A\mathbf r^k}$.

*In 2D gibt es nur zwei senkrechte Richtungen. Warum nicht nach zwei Schritten fertig?* In $\mathbb R^2$ folgt aus $\mathbf r^1 \perp \mathbf r^0$ und $\mathbf r^2 \perp \mathbf r^1$, dass $\mathbf r^2 \parallel \mathbf r^0$. Im Allgemeinen ist aber $\mathbf r^2 \neq 0$: Das Verfahren pendelt zwischen zwei senkrechten Richtungen und konvergiert nur asymptotisch. Euklidische Orthogonalität reicht nicht; für Abbruch nach $n$ Schritten braucht man $A$-Konjugiertheit, $\mathbf p_i^\mathsf T A\mathbf p_j = 0$ für $i \neq j$. CG erzwingt das, Steepest Descent nicht.

## 1b) Startwerte (Experiment)

Schritte vom Start $(-2,-2)$: 27, $(6,-4)$: 1, $(4,2)$: 1, $(0,2)$: 21.

*Von welchen Startwerten aus ist man in einem Schritt da?* Genau dann, wenn $\mathbf r^0 = \mathbf b - A\mathbf x^0$ ein Eigenvektor von $A$ ist. Geometrisch liegen diese Startpunkte auf den Hauptachsen der Ellipsen $f = \text{const}$ durch $\mathbf x^*$. (Probe: $(6,-4) - \mathbf x^* = (4,-2)$, Eigenwert 2; $(4,2) - \mathbf x^* = (2,4)$, Eigenwert 7.)

*Warum geht der erste Schritt von dort direkt zur Lösung?* $\mathbf r^0 = -\nabla f(\mathbf x^0)$ steht senkrecht auf der Höhenlinie. Auf einer Achse steht die Höhenlinie senkrecht zur Achse, also zeigt der negative Gradient entlang der Achse direkt zum Mittelpunkt $\mathbf x^*$; das Minimum der Liniensuche liegt genau dort.

## 1c) CG

```python
alpha = r @ r / (p @ (A @ p))
x = x + alpha * p
r_new = r - alpha * (A @ p)
beta = r_new @ r_new / (r @ r)
p_new = r_new + beta * p
r = r_new
p = p_new
```

Checks bestanden: „first step = first step of steepest descent“, „solution after 2 steps“, „the two directions are A-conjugate“ ($\mathbf d_0^\mathsf T A\,\mathbf d_1 = -3{,}6\cdot10^{-15}$, dagegen $\mathbf d_0^\mathsf T\mathbf d_1 = 2{,}07$).

*Warum braucht CG höchstens $n$ Schritte?* Die $\mathbf p_k$ sind $A$-konjugiert und ungleich null, also linear unabhängig; $n$ davon bilden eine Basis des $\mathbb R^n$. CG minimiert über den Krylov-Raum
$$K_n = \operatorname{span}\{\mathbf r^0, A\mathbf r^0, \dots, A^{n-1}\mathbf r^0\} = \operatorname{span}\{\mathbf p_0, \dots, \mathbf p_{n-1}\} = \mathbb R^n ,$$
nach $n$ Schritten ist der ganze Raum abgedeckt und $\mathbf x^n = \mathbf x^*$ (in exakter Arithmetik). Explizit: $\mathbf x^* - \mathbf x^0 = \sum_i \alpha_i\mathbf p_i$.

*Warum ist $\mathbf p_k^\mathsf T\mathbf r_k = \mathbf r_k^\mathsf T\mathbf r_k$?* Mit $\mathbf p_k = \mathbf r_k + \beta_{k-1}\mathbf p_{k-1}$ ist $\mathbf p_k^\mathsf T\mathbf r_k = \mathbf r_k^\mathsf T\mathbf r_k + \beta_{k-1}\,\mathbf p_{k-1}^\mathsf T\mathbf r_k$, und der letzte Term ist null, weil die vorige Liniensuche $\mathbf r_k \perp \mathbf p_{k-1}$ gemacht hat.

## 1d) Poisson-Problem: Jacobi, Steepest Descent, CG

| $N$ | Unbekannte | Jacobi | Steepest Descent | CG |
|--:|--:|--:|--:|--:|
| 16 | 15 | 946 | 946 | 8 |
| 32 | 31 | | 3834 | 16 |
| 64 | 63 | | 15422 | 32 |

*Steepest Descent wählt die beste Schrittweite. Warum nicht schneller als Jacobi?* Die Schrittweite ist nur lokal optimal; die Suchrichtungen sind euklidisch orthogonal, nicht $A$-konjugiert, also Zickzack. Beide Raten hängen an der Konditionszahl: Steepest Descent $\sim\left(\frac{\kappa-1}{\kappa+1}\right)^k$, Jacobi $\sim\rho(I - D^{-1}A)^k$. Beim Modellproblem ergeben beide $1 - O(h^2)$ pro Schritt; lokale Optimalität bringt keine bessere globale Rate.

*Das Residuum von CG wächst zuerst. Läuft CG in die falsche Richtung?* Nein. CG minimiert die $A$-Norm des Fehlers $\|\mathbf e^k\|_A$, und die fällt monoton. Das Residuum $\|\mathbf r^k\|_2$ wird nicht minimiert und darf zwischendurch wachsen.

*$N \to 2N$: Faktor für Steepest Descent, für CG?* Steepest Descent: $\kappa \sim N^2$, Rate $1 - O(1/N^2)$, also Schritte $\sim N^2$, Faktor $\approx 4$ (gemessen 4,05 und 4,02). CG: Rate $1 - O(1/N)$, Schritte $\sim N$, Faktor $\approx 2$ (gemessen genau 2).

## 1e) Funktionen gespeichert

`my_cg.py` mit `poisson_matrix`, `steepest_descent`, `cg`, `pcg`, `plot_paths`, `rel_residuals`. Bonus `pcg`: **[TODO Emil: ausfüllen oder Abschnitt streichen]**

# 2 Experimente

## 2a) Kosten

![Schritte bis $\|r\|/\|b\| < 10^{-8}$ über $N$, doppelt-logarithmisch. Gestrichelt $\kappa \approx 4N^2/\pi^2$, gepunktet $\sqrt\kappa$. Offener Punkt: Steepest Descent für $N = 1024$, mit dem Potenzgesetz hochgerechnet.](cost_2a.png){width=88%}

| $N$ | 16 | 32 | 64 | 128 | 256 | 512 | 1024 |
|:--|--:|--:|--:|--:|--:|--:|--:|
| Steepest Descent | 946 | 3834 | 15422 | 61820 | | | |
| CG | 8 | 16 | 32 | 64 | 128 | 256 | 512 |
| $\kappa \approx 4N^2/\pi^2$ | 104 | 415 | 1660 | 6640 | 26561 | 106243 | 424972 |

**Welche Steigungen?** Steepest Descent **2,01**, CG **1,00**. Steepest Descent folgt $\kappa \propto N^2$, CG folgt $\sqrt\kappa \propto N$ (Folie „Präkonditionierung“): Die Fehlerschranken sind $\left(\frac{\kappa-1}{\kappa+1}\right)^k$ bzw. $2\left(\frac{\sqrt\kappa-1}{\sqrt\kappa+1}\right)^k$, also $k \approx \frac{\ln 10^8}{2}\,\kappa$ bzw. $k \sim \sqrt\kappa$. Gemessen ist Steepest Descent konstant bei $9{,}1$ bis $9{,}3\,\kappa$ (vorhergesagt $\frac12\ln 10^8 = 9{,}2$). Für dieses $A$ ist $\frac{\kappa-1}{\kappa+1} = \cos\frac\pi N$, genau der Spektralradius von Jacobi; deshalb sind es bei $N = 16$ exakt so viele Schritte wie bei Jacobi.

CG braucht hier sogar genau $N/2$ Schritte $= \frac\pi4\sqrt\kappa$. Grund: $\mathbf b$ ist symmetrisch zur Mitte und enthält nur die ungeraden Sinus-Moden, also nur $N/2$ verschiedene Eigenwerte. Nach so vielen Schritten bricht CG exakt ab (1c), noch bevor die $\sqrt\kappa$-Schranke greift. Die Steigung bleibt dieselbe.

**Wie viele Schritte für $N = 1024$ mit Steepest Descent?** Hochgerechnet mit dem Potenzgesetz $\approx 4{,}0\cdot10^6$, aus $\ln 10^{-8}/\ln\cos\frac{\pi}{1024}$ $\approx 3{,}9\cdot10^6$. CG braucht 512, also rund 8000-mal weniger.

## 2b) Nicht symmetrisch: GMRES

$SAx = Sb$ mit $S = \operatorname{diag}(s_i)$, $s_i$ gleichverteilt in $[1, 10]$ (Seed 0), $N = 64$. Die Lösung ist dieselbe wie für $Ax = b$; $\kappa(A) = 1659$, $\kappa(SA) = 4016$.

![Relatives Residuum über die Iteration. Meine CG-Funktion auf $SA$; GMRES von SciPy ohne Restart (restart = 63) und mit restart = 20 (graue Linien: Neustarts).](gmres_2b.png){width=88%}

| | Schritte | Endresiduum |
|:--|--:|--:|
| meine CG | 2000 (Abbruch) | 27,7 |
| GMRES, restart = 63 | 63 | $9\cdot10^{-14}$ |
| GMRES, restart = 20 | 840 | $1\cdot10^{-8}$ |

**Warum scheitert CG?** $SA$ ist nicht symmetrisch. CG setzt voraus, dass $Ax = b$ das Minimum von $f(x) = \frac12 x^\mathsf T Ax - b^\mathsf T x$ ist; das gilt nur für symmetrisch positiv definite $A$ (für nicht symmetrisches $A$ ist $\nabla f = \frac12(A + A^\mathsf T)x - b$). Die kurze Rekursion für $\beta_k$ liefert dann keine $A$-konjugierten Richtungen mehr. Das Residuum steigt in den ersten Schritten auf $\approx 50$ und kommt in 2000 Schritten nie unter den Startwert 1 (Fehler in $x$ am Ende 0,24).

**Was speichert GMRES?** Alle bisherigen Basisvektoren des Krylov-Raums (Arnoldi, orthonormal) plus die Hessenberg-Matrix. Im Schritt $k$ minimiert GMRES $\|b - Ax\|$ über den ganzen Raum $K_k$; deshalb fällt das Residuum ohne Restart monoton (Test) und ist nach $n = 63$ Schritten exakt null. Kosten: $k$ Vektoren der Länge $n$ Speicher und $O(kn)$ Rechenaufwand für die Orthogonalisierung im Schritt $k$, wachsend mit $k$. Bei $n = 63$ sind das bis zu $63 \times 63$ Zahlen, bei großen Problemen nicht mehr tragbar.

**Was kostet ein Restart?** Nach 20 Schritten wird die Basis verworfen und neu angefangen; Speicher bleibt bei 20 Vektoren. Dafür geht die Information über den bisherigen Krylov-Raum verloren, der monotone Abstieg über den ganzen Raum ist weg, und die Konvergenz wird langsam: 840 statt 63 Schritte, also 13-mal so viele.

## 2c) Vorkonditionierer

SciPy `cg` auf $Ax = b$ und `gmres` (ohne Restart) auf $SAx = Sb$, $N = 64$, `rtol` $= 10^{-8}$, Vorkonditionierer als `M`.

| Vorkonditionierer | CG auf $A$ | GMRES auf $SA$ |
|:--|--:|--:|
| keiner | 32 | 63 |
| Jacobi ($P = D$) | 32 | 32 |
| ILU (`spilu`) | 1 | 1 |

**Warum hilft Jacobi bei $SA$, aber nicht bei $A$?** Die Diagonale von $A$ ist $I$, also ist $D^{-1}A = A$: nichts ändert sich. Die Diagonale von $SA$ ist $S$, also $D^{-1}SA = S^{-1}SA = A$ (im Code geprüft). Jacobi macht die Skalierung der Zeilen genau rückgängig, und GMRES löst wieder das gut skalierte Problem: 32 Schritte, wie CG auf $A$. Jacobi hilft gegen schlechte Skalierung, nicht gegen die schlechte Kondition des Laplace-Operators selbst.

**Warum braucht ILU nur einen Schritt?** Bei einer tridiagonalen Matrix entsteht bei der LU-Zerlegung kein Fill-in; L und U haben dieselbe Besetzungsstruktur wie $A$ (252 Einträge zusammen, $SA$ hat 187, die Diagonale steht in beiden). Die unvollständige Zerlegung ist hier also die vollständige, $P = LU = A$ und $P^{-1}A = I$: ein Schritt.

**Warum ist das im Allgemeinen kein Gratisessen?** Der Vorkonditionierer ist hier schon der direkte Löser (Folie „Direkte Löser“): Die Kosten stecken in der Zerlegung, nicht in der Iteration. In 2D und 3D entsteht bei LU viel Fill-in; ILU wirft es weg und ist dann nur eine Näherung, die mehrere Schritte braucht. Je mehr Fill-in man behält, desto weniger Schritte, aber desto teurer werden Zerlegung, Speicher und jede Anwendung von $P^{-1}$. Außerdem kann ILU instabil sein oder gar nicht existieren (Null-Pivot), und sie lässt sich schlecht parallelisieren. Ein guter Vorkonditionierer ist immer ein Kompromiss zwischen „nah an $A^{-1}$“ und „billig anzuwenden“.
