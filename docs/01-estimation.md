# 01　从延迟位置测量估计门心速度

[项目首页](../README.md) · **状态估计** · [轨迹规划](02-planning.md) · [刚体动力学](03-dynamics.md) · [NMPC](04-nmpc.md) · [PPO](05-ppo.md)

门心沿世界系 $Y$ 轴运动。传感器只测位置，规划器却要回答两个问题：门现在在哪里？等飞机抵达时，门又在哪里？这两次查询用同一份滤波结果，预测时长不同。

## 1.1　测量对应哪个时刻

用 $s_k$ 表示第 $k$ 个有效数据包的采样时间，$d_k$ 表示它到达程序的时间，$t$ 表示规划器的当前时间。以下时间均以秒计。能用的最新一帧满足 $s_k\le d_k\le t$。已知第 $k$ 帧之前的估计，先传播 $h=s_k-s_{k-1}$，在 $s_k$ 校正，最后传播到查询时间。丢包会改变 $h$。

令真实状态 $x_k=[y_k,v_k]^\top$，$y_k$ 是门心横坐标，$v_k$ 是横向速度。每个短时间步内，用一个均值为零、方差为 $\sigma_a^2$ 的随机常加速度 $a_k$ 描述匀速模型的误差。先对速度积分，再对位置积分。

$$
\begin{aligned}
v_k&=v_{k-1}+\int_0^h a_k\,du=v_{k-1}+h a_k,\\
y_k&=y_{k-1}+\int_0^h(v_{k-1}+u a_k)\,du\\
&=y_{k-1}+h v_{k-1}+\tfrac12 h^2a_k.
\end{aligned}
$$

收集状态与加速度的系数，得到状态转移和测量模型。$z_k$ 是测量值，$\nu_k$ 是独立的零均值测量噪声。

$$
\begin{aligned}
x_k&=F(h)x_{k-1}+G(h)a_k,\qquad z_k=Hx_k+\nu_k,\\
F(h)&=\begin{bmatrix}1&h\\0&1\end{bmatrix},\quad
G(h)=\begin{bmatrix}h^2/2\\h\end{bmatrix},\quad H=\begin{bmatrix}1&0\end{bmatrix}.
\end{aligned}
$$

## 1.2　从状态误差传播到协方差

用 $-$ 标出本次观测前的先验，$+$ 标出校正后的后验。估计误差定义为真实值减估计值，协方差为 $P=\mathbb E[ee^\top]$，这里假设误差均值为零。取条件均值后，加速度的均值消失，随机性留在协方差中。

$$
\begin{aligned}
\hat x_k^-&=F\hat x_{k-1}^+,\\
e_k^-&=x_k-\hat x_k^-=F e_{k-1}^++G a_k,\\
P_k^-&=\mathbb E[(F e_{k-1}^++G a_k)(F e_{k-1}^++G a_k)^\top]\\
&=F P_{k-1}^+F^\top+G\,\mathbb E[a_k^2]\,G^\top.
\end{aligned}
$$

末行用到了 $a_k$ 与上一时刻误差独立，故两个交叉项均为零。于是过程噪声协方差 $Q$ 与测量噪声方差 $R$ 为

$$
Q(h)=\sigma_a^2
\begin{bmatrix}h^4/4&h^3/2\\h^3/2&h^2\end{bmatrix},
\qquad R=\sigma_z^2.
$$

程序取 $\sigma_a=6\ \mathrm{m/s^2}$、$\sigma_z=0.02\ \mathrm m$。预测超过 20 ms 时分步传播，每步重新加上对应的 $Q$。一次 40 ms 的随机常加速度和两次独立的 20 ms 随机常加速度，得到的协方差一般不同。

## 1.3　为什么一次位置测量也能修正速度

把测量与预测的差称为新息 $\eta_k=z_k-H\hat x_k^-$。用一个两行一列的增益 $K$ 修正两个状态。先保留 $K$ 未知。

$$
\begin{aligned}
\hat x_k^+&=\hat x_k^-+K\eta_k,\\
\eta_k&=H(x_k-\hat x_k^-)+\nu_k=He_k^-+\nu_k,\\
e_k^+&=(I-KH)e_k^--K\nu_k.
\end{aligned}
$$

测量噪声与先验误差独立，展开误差外积得到代码使用的 Joseph 形式。

$$
\boxed{P_k^+=(I-KH)P_k^-(I-KH)^\top+KRK^\top}
$$

为求使均方误差最小的 $K$，记 $c=P_k^-H^\top$ 为状态与新息的互协方差，$S=HP_k^-H^\top+R>0$ 为新息方差。$S$ 是标量，可直接配方。

$$
\begin{aligned}
P_k^+&=P_k^- - Kc^\top-cK^\top+SKK^\top\\
&=P_k^- -cc^\top/S+S(K-c/S)(K-c/S)^\top.
\end{aligned}
$$

最后一项的迹为 $S\|K-c/S\|^2$，最小值为零。代入 $H=[1,0]$，得到

$$
\boxed{K_k=\frac{1}{P_{yy}^-+R}
\begin{bmatrix}P_{yy}^-\\P_{vy}^-\end{bmatrix}},
\qquad
\hat v_k^+=\hat v_k^-+\frac{P_{vy}^-}{P_{yy}^-+R}\eta_k.
$$

从上一节矩阵乘法还可以读出 $P_{vy}^-=P_{vy}^++hP_{vv}^++\sigma_a^2h^3/2$，右侧后验取自上一步。即使初始化时位置与速度的互协方差为零，速度不确定性也会传播到位置，从而让位置残差修正速度。

<details>
<summary>手算一次更新　从第一帧到第二帧</summary>

首帧位置取 0 m，速度初始化为零，初始协方差对角元为 0.0004 和 4。20 ms 后测得 0.04 m。预测位置仍为零。

$$
\begin{aligned}
P_{yy}^-&=0.0004+0.02^2\cdot4+36\cdot0.02^4/4=0.00200144,\\
P_{vy}^-&=0.02\cdot4+36\cdot0.02^3/2=0.080144,\\
S&=0.00240144,\qquad \eta=0.04.
\end{aligned}
$$

因此校正位置约 0.03334 m，速度约 1.335 m/s。若该帧延迟 40 ms 到达，查询到达时刻的位置还要再加 $0.04\times1.335$ m，得到约 0.0867 m。

</details>

## 1.4　把同一份后验交给两个查询

设 $t_g$ 为第二门计划穿越时刻，匀速预测的均值满足

$$
\begin{aligned}
\hat y(t)&=\hat y_k^++(t-s_k)\hat v_k^+,\\
\hat y(t_g)&=\hat y(t)+(t_g-t)\hat v_k^+\\
&=\hat y_k^++(t_g-s_k)\hat v_k^+.
\end{aligned}
$$

若误把到达时刻 $d_k$ 当成采样时刻，在后验相同的条件下会少算 $(d_k-s_k)\hat v_k^+$。若门随后变向，外推得更远也可能增加误差。[随机门实验](data/filter.csv)中，补偿后的当前位置 RMSE 从 2.63 降到 1.95 cm，而向前 300 ms 的位置绝对误差 P95 从 28.52 升至 30.50 cm。下一章在规划时另行检验周期预测。

**实现核对**　[Tracker.receive 与 query](../src/sensing.py)管理时间戳和数据包。[GateKF](../src/cpp/gate_kf.hpp)只在 update 中写入后验，predict 从副本出发。否则一次面向未来的查询就会把滤波器时钟推到下一帧之后。机体本身的状态由 MuJoCo 提供。

---

[项目首页](../README.md) · **状态估计** · [轨迹规划](02-planning.md) · [刚体动力学](03-dynamics.md) · [NMPC](04-nmpc.md) · [PPO](05-ppo.md)
