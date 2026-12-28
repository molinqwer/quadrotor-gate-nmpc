# 03　从旋翼推力到四旋翼的 13 维状态方程

[项目首页](../README.md) · [状态估计](01-estimation.md) · [轨迹规划](02-planning.md) · **刚体动力学** · [NMPC](04-nmpc.md) · [PPO](05-ppo.md)

世界系 $W$ 的第三轴向上，机体系 $B$ 的第三轴沿推力方向。左上标标明向量分量所在的坐标系。$\,{}^W R_B$ 把机体系分量变为世界系分量，满足 $\,{}^W\mathbf v={}^W R_B\,{}^B\mathbf v$。定义 $e_1,e_2,e_3$ 为三个标准单位列向量，所用坐标系写在左上角。

## 3.1　为什么控制器先要换算质心位置

模型的自由关节原点记为 $O$，质心记为 $C$。MuJoCo 返回的原点位置和质心位置有一个随姿态转动的偏移。令 $\,{}^B\mathbf d$ 表示从 $O$ 指向 $C$ 的机体系向量。令 $\,{}^B\boldsymbol\omega$ 为机体相对世界的角速度，用机体系表示。定义反对称矩阵 $[\mathbf w]_\times$ 满足 $[\mathbf w]_\times\mathbf d=\mathbf w\times\mathbf d$。

机体固定向量在世界系中的导数等于角速度叉乘该向量，因此 $\frac{d}{dt}{}^W R_B={}^W R_B[{}^B\boldsymbol\omega]_\times$。对位置求导，

$$
\begin{aligned}
{}^W\mathbf p_C&={}^W\mathbf p_O+{}^W R_B\,{}^B\mathbf d,\\
{}^W\mathbf v_C&={}^W\mathbf v_O+\left(\frac{d}{dt}{}^W R_B\right){}^B\mathbf d\\
&={}^W\mathbf v_O+{}^W R_B({}^B\boldsymbol\omega\times{}^B\mathbf d).
\end{aligned}
$$

本模型 $\,{}^B\mathbf d=(0,0,h)^\top$，$h\approx0.05396$ m。记角速度分量为 $(\omega_x,\omega_y,\omega_z)$，则叉乘结果为 $(h\omega_y,-h\omega_x,0)^\top$。这就是 [state](../src/airframe.py) 中角速度进入质心线速度的原因。下文位置和速度均指质心。

## 3.2　四路输入如何同时产生力和力矩

令 $u_i$ 为第 $i$ 路推力，单位 N，$\mathbf u=(u_1,u_2,u_3,u_4)^\top$。第 $i$ 个旋翼的施力点相对质心为 $\,{}^B\mathbf r_i=(x_i,y_i,z_i)^\top$。推力为 $u_i\,{}^Be_3$，反扭矩为 $\kappa_i u_i\,{}^Be_3$，有符号系数 $\kappa_i$ 来自模型的 gear 参数。

$$
\begin{aligned}
{}^B\boldsymbol\tau_i
&={}^B\mathbf r_i\times (u_i\,{}^Be_3)+\kappa_i u_i\,{}^Be_3\\
&=\begin{bmatrix}y_i u_i\\-x_i u_i\\0\end{bmatrix}
+\begin{bmatrix}0\\0\\\kappa_i u_i\end{bmatrix}
=\begin{bmatrix}y_i\\-x_i\\\kappa_i\end{bmatrix}u_i.
\end{aligned}
$$

把四个列向量按 [X2 执行器顺序](../src/x2/x2.xml)并排，得到力矩映射矩阵 $B_\tau$。总推力为 $T$。

$$
\boxed{
\begin{bmatrix}T\\{}^B\boldsymbol\tau\end{bmatrix}
=\begin{bmatrix}
1&1&1&1\\
-0.18&0.18&0.18&-0.18\\
0.14&0.14&-0.14&-0.14\\
-0.0201&0.0201&-0.0201&0.0201
\end{bmatrix}\mathbf u}
$$

矩阵下三行即 $B_\tau$。反扭矩符号按模型中**作用在机体上的力矩**确定。四路等推力时下三行分别相消。沿机体系第三轴施力时，安装高度 $z_i$ 没有进入力臂叉乘结果。

## 3.3　为什么只有四个输入就要预测六个自由度

机体系下推力相加为 $T\,{}^Be_3$。转到世界系，定义推力方向 $\,{}^W\mathbf b_3={}^WR_B\,{}^Be_3$。重力的大小为 $mg$，方向向下。牛顿第二定律给出

$$
\begin{aligned}
{}^W\dot{\mathbf p}&={}^W\mathbf v,\\
m\,{}^W\dot{\mathbf v}
&={}^WR_B(T\,{}^Be_3)-mg\,{}^We_3,\\
{}^W\dot{\mathbf v}
&=\frac{\sum_{i=1}^4u_i}{m}{}^W\mathbf b_3-g\,{}^We_3.
\end{aligned}
$$

在一个确定姿态下，瞬时可调的是沿 $\,{}^W\mathbf b_3$ 的推力大小。要改变水平加速度方向，通常需要先用差动推力改变姿态。力矩对姿态的影响由接下来的两组微分方程给出。

## 3.4　机体系的角动量方程

令 $J$ 为质心处、以机体系表示的惯量矩阵，$\,{}^B\mathbf L=J\,{}^B\boldsymbol\omega$ 为角动量。外力矩等于角动量在惯性系中的时间导数。先转到世界系，再用乘法法则。

$$
\begin{aligned}
{}^W\boldsymbol\tau
&=\frac{d}{dt}({}^WR_B\,{}^B\mathbf L)\\
&={}^WR_B[{}^B\boldsymbol\omega]_\times{}^B\mathbf L
+{}^WR_B J\,{}^B\dot{\boldsymbol\omega}.
\end{aligned}
$$

左乘旋转矩阵的转置，利用 $({}^WR_B)^\top{}^WR_B=I$，得到

$$
\begin{aligned}
B_\tau\mathbf u&={}^B\boldsymbol\omega\times(J\,{}^B\boldsymbol\omega)+J\,{}^B\dot{\boldsymbol\omega},\\
\boxed{{}^B\dot{\boldsymbol\omega}}&=\boxed{J^{-1}\left[B_\tau\mathbf u-{}^B\boldsymbol\omega\times(J\,{}^B\boldsymbol\omega)\right]}.
\end{aligned}
$$

MuJoCo 提供主惯量和主轴姿态。设 $U$ 把主轴系分量转到机体系，则先把角速度变回主轴系，乘主惯量，再转回机体系，得到 $J=U\,\mathrm{diag}(J_1,J_2,J_3)U^\top$。本项目读取的矩阵为

$$
J\approx
\begin{bmatrix}
0.0366517&0&-0.0021\\
0&0.0254117&0\\
-0.0021&0&0.0605280
\end{bmatrix}\ \mathrm{kg\,m^2}.
$$

即使悬停时角速度乘积项的一阶变化为零，$J^{-1}$ 仍可能把一个轴的力矩映射到多个轴的角加速度。

## 3.5　四元数运动学与数值漂移

令 $q_{WB}=(q_0,\mathbf q_v)$ 为标量在前、描述机体到世界旋转的单位四元数。为避免与机体系角速度混淆，以下用 $q_{WB}$ 表示整个四元数。时间 $\Delta t$ 内转角近似为 $\alpha=\|{}^B\boldsymbol\omega\|\Delta t$。增量绕机体轴旋转，所以乘在右边。

$$
\begin{aligned}
\Delta q
&=\left(\cos\frac{\alpha}{2},\
\frac{{}^B\boldsymbol\omega}{\|{}^B\boldsymbol\omega\|}\sin\frac{\alpha}{2}\right)\\
&=(1,\tfrac12{}^B\boldsymbol\omega\Delta t)+O(\Delta t^2),\\
q_{WB}(t+\Delta t)&=q_{WB}(t)\otimes\Delta q+O(\Delta t^2).
\end{aligned}
$$

零角速度处取连续极限。减去 $q_{WB}(t)$，除以 $\Delta t$ 并令其趋于零。将四元数乘积按标量和向量分量展开，

$$
\dot q_{WB}=\tfrac12q_{WB}\otimes(0,{}^B\boldsymbol\omega)
=\tfrac12
\begin{bmatrix}
-\mathbf q_v^\top{}^B\boldsymbol\omega\\
q_0{}^B\boldsymbol\omega+\mathbf q_v\times{}^B\boldsymbol\omega
\end{bmatrix}.
$$

[预测模型](../src/generate.py)在右侧加上 $4(1-q_{WB}^\top q_{WB})q_{WB}$。令 $s=q_{WB}^\top q_{WB}$。上式的纯旋转部分与四元数正交，内积中两个点积相消，叉乘与 $\mathbf q_v$ 正交。因此加入校正后的模长平方满足

$$
\dot s=2q_{WB}^\top\dot q_{WB}=8(1-s)s.
$$

在 $s=1$ 时校正为零。接近单位球面时，$s>1$ 则减小，$0<s<1$ 则增大。这个数值校正没有增加物理执行器。

**模型接口**　位置 3 维、线速度 3 维、单位四元数 4 维、角速度 3 维，共 13 个状态分量。单位模约束使姿态只有三个独立自由度。下一章使用这 13 个分量做预测，四路推力是优化变量。

<details>
<summary>悬停自检　等推力和零角速度能否保持初始状态</summary>

水平姿态下 $\,{}^W\mathbf b_3={}^We_3$。模型质量 $m=1.325$ kg，取 $g=9.81$ m/s²，四路各给 $mg/4\approx3.2496$ N，总推力抵消重力，三个力矩为零。若初始线速度、角速度均为零且四元数单位化，则上述四组状态导数全为零。若初始线速度非零，合力为零只保证速度保持不变。

</details>

---

[项目首页](../README.md) · [状态估计](01-estimation.md) · [轨迹规划](02-planning.md) · **刚体动力学** · [NMPC](04-nmpc.md) · [PPO](05-ppo.md)
