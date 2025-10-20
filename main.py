import numpy as np
import matplotlib.pyplot as plt
from math import factorial

# ============================================================
# (5.2) Modified Davidson–Duclos Test Statistic (for SD)
# ============================================================
# 本程式根據 Chan et al. (2020) 實作第 (5.2) 式，
# 用於「風險規避者」的第 j 階隨機支配 (Stochastic Dominance, SD) 檢定。
#
# T_j(x) = [ F̂_j(x) - Ĝ_j(x) ] / sqrt( V̂_j(x) )
# 其中：
#   F̂_j(x), Ĝ_j(x)：第 j 階經驗積分函數
#   V̂_j(x)：估計變異數，考慮樣本間變異與共變異
# ============================================================


# ---------- 工具函數 ----------
def _pos_part(a):
    """(a)_+ = max(a, 0)
    用於表示「正部份」，只保留正差。
    """
    return np.maximum(a, 0.0)

def _indicator(a):
    """1_{a>0}
    指示函數：若 a > 0 回傳 1，否則 0。
    在 j=1 時 (x - h)_+^0 = 1_{x>h}。
    """
    return (a > 0).astype(float)

def _power_pos(a, p):
    """(a)_+^p
    若 p=0 則回傳指示函數；否則回傳正部份的 p 次方。
    """
    if p == 0:
        return _indicator(a)
    return _pos_part(a) ** p


# ---------- 經驗 j 次積分 ----------
def H_hat(samples, x, j):
    """
    (公式)  \hat H_j(x) = (1 / (N_h * (j-1)!)) * Σ_i (x - h_i)_+^(j-1)
    代表第 j 階積分的經驗估計。
    當 j=1 時相當於累積分布函數 (CDF)。
    """
    samples = np.asarray(samples)
    x = np.asarray(x)
    Nh = samples.size
    p = j - 1
    denom = Nh * factorial(p)

    # Broadcasting: 計算所有 x_k 與樣本 h_i 的 (x_k - h_i)_+^(j-1)
    vals = _power_pos(x[..., None] - samples[None, :], p)
    return vals.sum(axis=-1) / denom


# ---------- 單邊變異數項 ----------
def V_hat_H(samples, x, j):
    """
    (公式)  \hat V_{H_j}(x) = (1/N_h) * [ (1 / (N_h ((j-1)!)^2)) * Σ_i (x - h_i)_+^(2(j-1)) - ( \hat H_j(x) )^2 ]
    表示單一樣本組（F 或 G）下第 j 階積分估計的不確定度。
    """
    samples = np.asarray(samples)
    x = np.asarray(x)
    Nh = samples.size
    p = j - 1

    Hj = H_hat(samples, x, j)
    term = _power_pos(x[..., None] - samples[None, :], 2 * p).sum(axis=-1)
    return (1.0 / Nh) * (term / (Nh * (factorial(p) ** 2)) - Hj ** 2)


# ---------- 交叉變異數項 ----------
def V_hat_FGj(f_samples, g_samples, x, j):
    """
    (公式)  \hat V_{FG_j}(x) = 1/(N_f N_g ((j-1)!)^2) * Σ_i (x - f_i)_+^(j-1)(x - g_i)_+^(j-1)
                             - (m / (N_f N_g)) * \hat F_j(x)\hat G_j(x)
    表示兩組樣本的共變異部分。
    這能消除樣本重疊時帶來的估計偏誤。
    """
    f = np.asarray(f_samples)
    g = np.asarray(g_samples)
    x = np.asarray(x)
    Nf, Ng = f.size, g.size
    m = min(Nf, Ng)
    p = j - 1
    coef = 1.0 / (Nf * Ng * (factorial(p) ** 2))

    # 前 m 筆樣本配對計算
    prod_sum = (_power_pos(x[..., None] - f[:m][None, :], p) *
                _power_pos(x[..., None] - g[:m][None, :], p)).sum(axis=-1)

    Fj = H_hat(f, x, j)
    Gj = H_hat(g, x, j)
    return coef * prod_sum - (m / (Nf * Ng)) * (Fj * Gj)


# ---------- 主檢定統計量 ----------
def T_j(f_samples, g_samples, x_grid, j, eps=1e-12):
    """
    (公式 5.2)
    T_j(x) = ( \hat F_j(x) - \hat G_j(x) ) / sqrt( \hat V_j(x) )
    用於風險規避者的隨機支配檢定。
    """
    Fj = H_hat(f_samples, x_grid, j)
    Gj = H_hat(g_samples, x_grid, j)

    VF = V_hat_H(f_samples, x_grid, j)
    VG = V_hat_H(g_samples, x_grid, j)
    VFG = V_hat_FGj(f_samples, g_samples, x_grid, j)

    # 合併變異數
    Vj = VF + VG - 2.0 * VFG
    return (Fj - Gj) / np.sqrt(np.maximum(Vj, eps))


# ============================================================
# 使用範例（模擬投資報酬）
# ============================================================
if __name__ == "__main__":
    # 設定字型：優先使用支援數學符號的字型
    plt.rcParams['font.family'] = ['Arial Unicode MS', 'Hiragino Sans', 'Heiti TC', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False  # 解決負號顯示問題
    seed = np.random.SeedSequence().entropy
    rng = np.random.default_rng(seed)
    print(f"使用隨機種子: {seed}")
    f = rng.normal(loc=0.0, scale=1.0, size=1_000)   # 樣本 F（例如 S&P 500 報酬）
    g = rng.normal(loc=3.0, scale=2.5, size=900)     # 樣本 G（例如 Nasdaq 100 報酬）
    x_grid = np.linspace(min(f.min(), g.min()), max(f.max(), g.max()), 200)

    j = 3  # 第三階（TSD）

    print("Step 1: 計算第 j 階積分函數 (Ĥ_j)")
    F3 = H_hat(f, x_grid, j)
    G3 = H_hat(g, x_grid, j)
    print(f"F_3(x) 與 G_3(x) 的樣本前五項差異:\n{(F3 - G3)[:5]}")

    print("\nStep 2: 計算單邊變異數 (V̂_H)")
    VF = V_hat_H(f, x_grid, j)
    VG = V_hat_H(g, x_grid, j)
    print(f"V_F3(x) 平均值: {VF.mean():.6f},  V_G3(x) 平均值: {VG.mean():.6f}")

    print("\nStep 3: 計算交叉變異數 (V̂_FG)")
    VFG = V_hat_FGj(f, g, x_grid, j)
    print(f"V_FG3(x) 平均值: {VFG.mean():.6f}")

    print("\nStep 4: 計算合併變異數 V_3 與統計量 T_3(x)")
    # 先把組成 T 的各項算好，方便輸出細節
    Fj = H_hat(f, x_grid, j)
    Gj = H_hat(g, x_grid, j)
    VF = V_hat_H(f, x_grid, j)
    VG = V_hat_H(g, x_grid, j)
    VFG = V_hat_FGj(f, g, x_grid, j)
    Vj = VF + VG - 2.0 * VFG
    T3 = (Fj - Gj) / np.sqrt(np.maximum(Vj, 1e-12))

    # 1) 關鍵統計量摘要
    t3_min_idx = np.argmin(T3)
    t3_max_idx = np.argmax(T3)
    print(f"min  T_3(x) = {T3[t3_min_idx]:.4f} at x = {x_grid[t3_min_idx]:.6f}")
    print(f"max  T_3(x) = {T3[t3_max_idx]:.4f} at x = {x_grid[t3_max_idx]:.6f}")

    # 根據符號粗略判斷誰支配誰（沒有套臨界值前，先看正負佔比作直覺判斷）
    neg_ratio = (T3 < 0).mean()
    pos_ratio = (T3 > 0).mean()
    print(f"T_3(x)<0 的比例: {neg_ratio*100:.2f}%   T_3(x)>0 的比例: {pos_ratio*100:.2f}%")

    # 2) 顯示前幾個網格點的明細（x, F_3, G_3, V_3, T_3）
    #    這裡列出前 10 筆，你可自行調整
    k_show = 10
    header = f"{'idx':>4}  {'x':>10}  {'F_3(x)':>12}  {'G_3(x)':>12}  {'V_3(x)':>12}  {'T_3(x)':>10}"
    print("\n[前幾個網格點的明細]")
    print(header)
    for i in range(min(k_show, len(x_grid))):
        print(f"{i:4d}  {x_grid[i]:10.6f}  {Fj[i]:12.6e}  {Gj[i]:12.6e}  {Vj[i]:12.6e}  {T3[i]:10.6f}")

    # 3) 另列出「極端」的幾個點（|T| 最大的前 10 個）
    top_k = 10
    top_idx = np.argsort(-np.abs(T3))[:top_k]
    print("\n[|T_3(x)| 最大的前 10 個點]")
    print(header)
    for i, idx in enumerate(top_idx, 1):
        print(f"{i:4d}  {x_grid[idx]:10.6f}  {Fj[idx]:12.6e}  {Gj[idx]:12.6e}  {Vj[idx]:12.6e}  {T3[idx]:10.6f}")

    # 4) 使用 matplotlib 視覺化分布相關內容
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('第三階隨機支配檢定結果 (TSD Test Results)', fontsize=16, fontweight='bold')
    
    # 子圖 1: 第三階積分函數比較
    axes[0, 0].plot(x_grid, Fj, 'b-', linewidth=2, label='F_3(x) (樣本 F)')
    axes[0, 0].plot(x_grid, Gj, 'r-', linewidth=2, label='G_3(x) (樣本 G)')
    axes[0, 0].set_xlabel('x')
    axes[0, 0].set_ylabel('第三階積分函數值')
    axes[0, 0].set_title('第三階積分函數比較')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 子圖 2: 積分函數差異
    diff = Fj - Gj
    axes[0, 1].plot(x_grid, diff, 'g-', linewidth=2)
    axes[0, 1].axhline(y=0, color='k', linestyle='--', alpha=0.5)
    axes[0, 1].set_xlabel('x')
    axes[0, 1].set_ylabel('F_3(x) - G_3(x)')
    axes[0, 1].set_title('積分函數差異')
    axes[0, 1].grid(True, alpha=0.3)
    
    # 子圖 3: 變異數 V_3(x)
    axes[1, 0].plot(x_grid, Vj, 'm-', linewidth=2)
    axes[1, 0].set_xlabel('x')
    axes[1, 0].set_ylabel('V_3(x)')
    axes[1, 0].set_title('合併變異數')
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].set_yscale('log')  # 使用對數尺度，因為變異數通常很小
    
    # 子圖 4: 檢定統計量 T_3(x)
    axes[1, 1].plot(x_grid, T3, 'orange', linewidth=2)
    axes[1, 1].axhline(y=0, color='k', linestyle='--', alpha=0.5)
    axes[1, 1].set_xlabel('x')
    axes[1, 1].set_ylabel('T_3(x)')
    axes[1, 1].set_title('檢定統計量 T_3(x)')
    axes[1, 1].grid(True, alpha=0.3)
    
    # 標記極值點
    axes[1, 1].plot(x_grid[t3_min_idx], T3[t3_min_idx], 'ro', markersize=8, label=f'min T_3 = {T3[t3_min_idx]:.3f}')
    axes[1, 1].plot(x_grid[t3_max_idx], T3[t3_max_idx], 'bo', markersize=8, label=f'max T_3 = {T3[t3_max_idx]:.3f}')
    axes[1, 1].legend()
    
    plt.tight_layout()
    plt.show()
    
    print("\n已生成視覺化圖表，包含：")
    print("  • 第三階積分函數比較 (F_3 vs G_3)")
    print("  • 積分函數差異 (F_3 - G_3)")
    print("  • 合併變異數 V_3(x)")
    print("  • 檢定統計量 T_3(x)")

    # 5) 最後仍可保留你原來的 max|T| 指標
    T3_max_abs = np.abs(T3).max()
    print(f"\n最大絕對值統計量 max|T_3(x)| = {T3_max_abs:.4f}")

    print("\n解讀提示：")
    print("  • 若多數 x 上 T_3(x) 明顯 < 0，直覺上可視為 F 支配 G；反之則 G 支配 F。")
    print("  • 嚴謹做法需用 bootstrap 產生臨界值 M_α，比較 max_x |T_3(x)|、max_x T_3(x)、min_x T_3(x)。")
    print("  • 視覺化圖表可幫助直觀理解兩分布間的隨機支配關係。")