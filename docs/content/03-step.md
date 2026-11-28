## One small step: what $\exp(\Delta t\,K)$ does

Over a short interval the generator is nearly constant, so

$$Q(t+\Delta t)\approx\exp\!\big(\Delta t\,K_\theta(t)\big)\,Q(t).$$

The animation zooms into the tangent space $T_{Q(t)}\mathrm{SO}(\infty)=\{K\,Q(t):K^*=-K\}$: the path's velocity there is $K_\theta(t)\,Q(t)$, and $\exp$ carries a short step in it back onto $\mathrm{SO}(\infty)$.

Write $\alpha=\alpha_\theta^t$, $\beta=\beta_\theta^t$, and take them orthonormal first. Then

$$K\alpha=-\beta,\qquad K\beta=\alpha,\qquad Kf=0\ \text{ for } f\perp\mathrm{span}\{\alpha,\beta\}.$$

$K$ is the generator of rotations in the plane $\mathrm{span}\{\alpha,\beta\}$, and its exponential rotates that plane by the angle $\Delta t$ while fixing everything orthogonal to it. With $a=\langle\alpha,f\rangle$ and $b=\langle\beta,f\rangle$,

$$\exp(\Delta t\,K)\,f=f+(\cos\Delta t-1)\,(a\,\alpha+b\,\beta)+\sin\Delta t\,(b\,\alpha-a\,\beta).$$

This is an operator on an infinite-dimensional space, but it sees each function only through two numbers. The right panel of the animation is the plane $\mathrm{span}\{\alpha,\beta\}$, and each arrow is a function's projection $(a,b)$.

For general $\alpha,\beta$ the picture is the same with a different speed: restricted to the plane, $K$ has eigenvalues $\pm i\omega$ with

$$\omega^2=\|\alpha\|^2\|\beta\|^2-\langle\alpha,\beta\rangle^2,$$

so the plane turns by the angle $\omega\,\Delta t$.

### Every function turns

The animation then turns four Fourier functions, one after another, in the same plane. Each moves by an amount set by its own projection: a function almost orthogonal to the plane barely changes, one inside it turns by the full angle.

### Inner products by quadrature

The dots on every curve in the animation are quadrature points. Every $e_k^t$ is a function we can evaluate anywhere, because it is $e_k$ plus finitely many multiples of earlier $\alpha$'s and $\beta$'s. The two inner products a step needs are computed at quadrature points $x_1,\dots,x_N$ with weights $w_i$:

$$\langle\alpha,f\rangle\approx\sum_{i=1}^N w_i\,\alpha(x_i)\,f(x_i).$$

### The Cayley step

We do not exponentiate. Each step uses the Cayley transform, with $K_\ell$ the generator at the step's midpoint:

$$\exp(\Delta t\,K_\ell)\approx\mathrm{Cay}(\Delta t\,K_\ell)=\big(I-\tfrac{\Delta t}{2}K_\ell\big)^{-1}\big(I+\tfrac{\Delta t}{2}K_\ell\big).$$

It is exactly orthogonal for any step size. With $h=\Delta t/2$, the factors $I\pm hK$ commute and $(I+hK)^*=I-hK$, so

$$\mathrm{Cay}^*\,\mathrm{Cay}=(I-hK)(I+hK)^{-1}(I-hK)^{-1}(I+hK)=I .$$

### Only a 2×2 solve

Write $K=UJU^*$ with $U c=c_1\alpha+c_2\beta$, $U^*f=(\langle\alpha,f\rangle,\langle\beta,f\rangle)$, $J=\begin{pmatrix}0&1\\-1&0\end{pmatrix}$ and $G=U^*U$ the $2\times2$ Gram matrix of $\alpha,\beta$. The push-through identity turns the operator inverse into a $2\times 2$ one:

$$\mathrm{Cay}(\Delta t\,K)=I+2h\,U\,(I_2-hJG)^{-1}J\,U^* .$$

Applied to one function, a step is two inner products, a $2\times2$ solve and a sum of two functions: $O(N)$ work. When $\alpha,\beta$ are orthonormal, the Cayley step turns the plane by $2\arctan(\Delta t/2)=\Delta t-\Delta t^3/12+\dots$ instead of $\Delta t$; it is orthogonal either way. The code generalizes this to generators of higher finite rank, with a small dense solve.
