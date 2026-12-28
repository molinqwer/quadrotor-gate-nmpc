# 04　从参考轨迹到一次 SQP-RTI 求解

[项目首页](../README.md) · [状态估计](01-estimation.md) · [轨迹规划](02-planning.md) · [刚体动力学](03-dynamics.md) · **NMPC** · [PPO](05-ppo.md)

上一章给出了从推力到状态导数的模型。控制问题反过来问：已知当前状态和未来 0.60 s 的参考轨迹，四个旋翼这一拍各应给多少推力？下面按 [table](../src/gate_run.py)、[generate](../src/generate.py)、[control](../src/bridge.c) 的数据顺序推导。

## 4.1　把加速度变为姿态和总推力参考

沿用第三章的世界系 $W$、机体系 $B$。下标 $d$ 表示参考量。设规划器给出 $\,{}^W\mathbf p_d,{}^W\mathbf v_d,{}^W\mathbf a_d$。若恰好跟踪参考，平动力学要求

$$
\begin{aligned}
m\,{}^W\mathbf a_d&=T_d\,{}^W\mathbf b_{3,d}-mg\,{}^We_3,\\
T_d\,{}^W\mathbf b_{3,d}&=m({}^W\mathbf a_d+g\,{}^We_3).
\end{aligned}
$$

推力轴长度为 1，总推力非负。两边取范数得到大小，再除以大小得到方向。

$$
\boxed{\begin{aligned}
T_d&=m\|{}^W\mathbf a_d+g\,{}^We_3\|,\\
{}^W\mathbf b_{3,d}&=\frac{{}^W\mathbf a_d+g\,{}^We_3}{\|{}^W\mathbf a_d+g\,{}^We_3\|}.
\end{aligned}}
$$

推力方向只确定两个姿态自由度。项目将世界系第一轴投影到垂直于推力轴的平面，作为机头参考。代码用两次叉乘构造正交基。

$$
\begin{aligned}
{}^W\mathbf b_{2,d}&=\frac{{}^W\mathbf b_{3,d}\times{}^We_1}
{\|{}^W\mathbf b_{3,d}\times{}^We_1\|},\\
{}^W\mathbf b_{1,d}&={}^W\mathbf b_{2,d}\times{}^W\mathbf b_{3,d},\\
{}^WR_{B,d}&=[{}^W\mathbf b_{1,d},{}^W\mathbf b_{2,d},{}^W\mathbf b_{3,d}].
\end{aligned}
$$

由向量三重积，未归一化的机头向量为 $\,{}^We_1-({}^We_1^\top{}^W\mathbf b_{3,d}){}^W\mathbf b_{3,d}$。当总推力为零或推力轴与世界系第一轴共线时，上式出现零分母，当前参考生成器要求轨迹避开这些情况。

## 4.2　角速度和四路参考从哪里来

用 $R_d={}^WR_{B,d}$ 表示上节矩阵。刚体运动学给出 $\dot R_d=R_d[{}^B\boldsymbol\omega_d]_\times$。左乘 $R_d^\top$，利用列正交性，

$$
R_d^\top\dot R_d=
\begin{bmatrix}
0&-\omega_{z,d}&\omega_{y,d}\\
\omega_{z,d}&0&-\omega_{x,d}\\
-\omega_{y,d}&\omega_{x,d}&0
\end{bmatrix}.
$$

代码以 1 ms 为间隔对 $R_d$ 做数值微分，按 Python 零起始索引读取矩阵的 $(2,1),(0,2),(1,0)$ 三个元素。四路前馈参考取 $u_{i,d}=T_d/4$。这组参考的合力矩为零。如果参考在转动，优化器可通过差动推力提供所需力矩，代价中允许每路偏离均分值。

<details>
<summary>从第二章的三轴加速度逐项核对 3.860 s 的参考行</summary>

取名义轨迹，暂不施加在线横移。加速度加重力补偿后为 $(-0.31637,2.33296,11.05641)^\top$ m/s²。其长度约为 11.3043 m/s²，于是

$$
\begin{aligned}
{}^W\mathbf b_{3,d}&\approx(-0.02799,0.20638,0.97807)^\top,\\
T_d&\approx1.325\times11.3043=14.9782\ \mathrm N,\\
u_{i,d}&\approx3.74455\ \mathrm N.
\end{aligned}
$$

用 `table(spline(schedule()))[3860]` 核对。前 6 项为位置、速度，接下来两组三维向量为推力轴、机头轴，再后面是机体系角速度，最后 4 项为推力参考。在线重规划后同一时刻对应另一条参考，不能直接拿这四个数与飞行日志做差来计算控制误差。

</details>

## 4.3　为什么状态是 13 维，代价却有 19 项

将第三章的状态与控制输入写成

$$
x=({}^W\mathbf p,{}^W\mathbf v,q_{WB},{}^B\boldsymbol\omega),\qquad
\mathbf u=(u_1,u_2,u_3,u_4)^\top.
$$

四元数 $q_{WB}$ 与 $-q_{WB}$ 表示同一个姿态。若直接用分量作差，两个相反的单位四元数之间距离为 2，尽管物理姿态完全相同。因此用旋转矩阵两列形成姿态残差，剩下一列由正交关系确定。定义阶段输出 $h$ 与终端输出 $h_f$。

$$
\begin{aligned}
h_f(x)&=({}^W\mathbf p,{}^W\mathbf v,{}^W\mathbf b_3,{}^W\mathbf b_1,{}^B\boldsymbol\omega)\in\mathbb R^{15},\\
h(x,\mathbf u)&=(h_f(x),\mathbf u)\in\mathbb R^{19}.
\end{aligned}
$$

第 $k$ 段按相同顺序排列的参考记为 $y_{d,k}$，末端参考 $y_{d,N}$ 只取前 15 项。定义 $\|r\|_W^2=r^\top Wr$。若 $W$ 为对角阵，它等于每个残差平方乘对应权重再求和。

| 残差分组 | 阶段对角权重 |
|---|---|
| 位置、速度 | 350, 350, 450 和 25, 25, 35 |
| 推力轴、机头轴 | 9, 9, 9 和 2, 2, 2 |
| 机体系角速度 | 0.35, 0.35, 0.25 |
| 四路推力 | 各 0.045 |

终端权重 $W_f$ 是阶段矩阵前 15 维主块的 0.22 倍。权重属于设计选择，动力学本身不给出这些数字。

## 4.4　一个控制周期内的非线性优化

令 $N=20$。第一个间隔 $\Delta t_0=0.005$ s，与控制周期相同。其余 19 段各为 $(0.60-0.005)/19\approx0.03132$ s。[控制器](../src/controller.py)累加每段时长获得参考采样时刻，主循环将其舍入到最近的毫秒。

记 $f(x,\mathbf u)$ 为第三章四组导数组成的连续模型。将它在一段内按常值推力积分，得到 $F_k$。四阶显式 Runge–Kutta 一步的形式如下，其中 $d=\Delta t_k$。

$$
\begin{aligned}
k_1&=f(x,\mathbf u),\\
k_2&=f(x+d k_1/2,\mathbf u),\\
k_3&=f(x+d k_2/2,\mathbf u),\\
k_4&=f(x+d k_3,\mathbf u),\\
F_k(x,\mathbf u)&=x+\tfrac d6(k_1+2k_2+2k_3+k_4).
\end{aligned}
$$

用 $x_{\rm now}$ 表示反馈状态，显式保留各节点状态与各段推力。每段残差为 $r_k=h(x_k,\mathbf u_k)-y_{d,k}$，末端为 $r_N=h_f(x_N)-y_{d,N}$。写出多重射击问题，

$$
\boxed{\begin{aligned}
\min_{x_{0:N},\,\mathbf u_{0:N-1}}\quad
&\frac12\sum_{k=0}^{N-1}\Delta t_k\|r_k\|_W^2+\frac12\|r_N\|_{W_f}^2\\
\text{约束}\quad &x_0=x_{\rm now},\\
&x_{k+1}=F_k(x_k,\mathbf u_k),\\
&0\le u_{i,k}\le13\ \mathrm N,\quad i=1,\dots,4.
\end{aligned}}
$$

门框位置通过参考序列影响代价。该问题没有加入门框距离约束，因此小跟踪误差仍可能伴随穿门失败。

## 4.5　从非线性问题到本次二次规划

在当前迭代点 $(\bar x_k,\bar{\mathbf u}_k)$ 附近，写 $x_k=\bar x_k+\delta x_k$，$\mathbf u_k=\bar{\mathbf u}_k+\delta\mathbf u_k$。横线表示本次展开点，$\delta$ 表示优化器要解的增量。令 $A_k,B_k$ 分别是 $F_k$ 对状态、输入在展开点的雅可比矩阵。一阶展开再移项，

$$
\begin{aligned}
\bar x_{k+1}+\delta x_{k+1}
&\approx F_k(\bar x_k,\bar{\mathbf u}_k)+A_k\delta x_k+B_k\delta\mathbf u_k,\\
d_k&=F_k(\bar x_k,\bar{\mathbf u}_k)-\bar x_{k+1},\\
\delta x_{k+1}&=A_k\delta x_k+B_k\delta\mathbf u_k+d_k.
\end{aligned}
$$

最后一行是二次子问题所采用的线性约束。若上一次的节点不完全满足当前离散动力学，缺口 $d_k$ 必须保留。相应的初值和输入界变为 $\delta x_0=x_{\rm now}-\bar x_0$ 和 $-\bar u_{i,k}\le\delta u_{i,k}\le13-\bar u_{i,k}$。

把状态和输入堆叠为 $z_k$，记 $C_k$ 为残差对 $z_k$ 的雅可比，$\bar r_k$ 为展开点的残差。暂略下标和时长系数。将 $r\approx\bar r+C\delta z$ 代回单项代价，

$$
\begin{aligned}
&\tfrac12(\bar r+C\delta z)^\top W(\bar r+C\delta z)\\
={}&\tfrac12\bar r^\top W\bar r
+\tfrac12\bar r^\top WC\delta z
+\tfrac12\delta z^\top C^\top W\bar r
+\tfrac12\delta z^\top C^\top WC\delta z\\
={}&\tfrac12\bar r^\top W\bar r+
(C^\top W\bar r)^\top\delta z+
\tfrac12\delta z^\top(C^\top WC)\delta z.
\end{aligned}
$$

两个交叉项是相同的标量，常数项不影响最优增量。由此得到 Gauss–Newton 二次项与线性项，

$$
\boxed{H_{\rm GN}=C^\top WC,\qquad g_{\rm QP}=C^\top W\bar r.}
$$

终端项按同样方法处理，只含状态增量。把各段代价与线性约束合在一起，得到一个时变二次规划。HPIPM 部分凝聚到 5 个区段后求解。这里的 $B_k$ 是离散模型输入雅可比，与上一章的力矩映射 $B_\tau$ 不同。

## 4.6　为什么下一拍可以换参考

完整 SQP 可以在同一份反馈状态上反复更新展开点。当前配置使用 SQP-RTI，每个反馈周期执行一次 SQP 迭代。由 $\bar{\mathbf u}_0+\delta\mathbf u_0$ 得到第一个推力向量，剩余解为后续迭代提供初值。[C 接口](../src/bridge.c)保留原节点上的迭代解。由于后面每段约 31 ms，机械地整体左移一个节点会超过 5 ms 的反馈周期。

[仿真主循环](../src/run_gate.py)在本周期先计算新指令，再用上周期指令推进 5 次物理步。电机实际推力 $f_m$ 满足一阶模型 $\dot f_m=(u-f_m)/\tau_m$。一个物理步内 $u$ 固定，积分得到

$$
f_m(t+\Delta)=u+(f_m(t)-u)e^{-\Delta/\tau_m}
=f_m(t)+(1-e^{-\Delta/\tau_m})(u-f_m(t)).
$$

取 $\Delta=1$ ms、$\tau_m=15$ ms，每步缩小约 6.45% 的剩余差值。该滞后存在于执行端，13 维预测模型未额外引入四个电机状态。下一次求解始终使用最新机体反馈和最新参考，无需等待姿态到达上次目标。

**核验范围**　[8030 的记录](data/flight_8030.csv)包含 1,800 行。三维位置 RMSE 约 0.64 cm，求解器内部计时 P95 约 0.255 ms。这个分位数未包括重规划、仿真或渲染，单次仿真也不能证明所有初始条件下的闭环稳定性。

---

[项目首页](../README.md) · [状态估计](01-estimation.md) · [轨迹规划](02-planning.md) · [刚体动力学](03-dynamics.md) · **NMPC** · [PPO](05-ppo.md)
