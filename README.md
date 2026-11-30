Overview 

A complete pipeline for nonlinear trajectory optimization and tracking control of a planar double pendulum (a double robotic arm) system. The project combines nonlinear multibody dynamics, numerical optimization (Newton's method with Armijo line search), finite horizon LQR, and Model Predictive Control (MPC) to generate and track reference trajectories between equilibrium configurations. 

System model 

The plant is a planar double pendulum with: 

States: x = [θ₁, θ₂, θ̇₁, θ̇₂]ᵀ (4 states) 

Control input: torque u applied at the first joint only (underactuated) 

Parameters: masses m₁, m₂; lengths l₁, l₂; center of mass distances r₁, r₂; inertias I₁, I₂; viscous friction coefficients f₁, f₂; gravity g 

Dynamics are derived from the standard multi body equations (mass matrix M(θ), Coriolis/centrifugal terms C, gravity G, and friction F): 

M(θ)θ̈ + C(θ, θ̇) + G(θ) + F(θ̇) = [u; 0] 

The continuous time dynamics are discretized with forward Euler. The same routine returns the discrete time Jacobians A = ∂f/∂x and B = ∂f/∂u needed for linearization based control. Auxiliary functions compute the second link acceleration given first link motion (used for quasi-static planning). 

Reference trajectory generation 

Two types of references connecting equilibrium points are generated: 

Smooth trajectory: cubic smooth step (S shaped) polynomial transition for θ₁ and the gravity compensating torque. Intermediate states filled by the polynomial; velocities implicitly zero outside the transition window. 

Quasistatic trajectory: θ₁ follows a smooth step; θ₂, θ̇₂, and θ̈₂ obtained by integrating the second link dynamics treating the first link as prescribed motion. Required torque recovered from the full dynamics equation (accelerations set to zero for the quasistatic approximation in the final torque computation). 

Both references live on a fixed time grid (default t_f = 20 s, Δt = 0.01 s). 

Trajectory optimization (Newton + Armijo) 

An offline trajectory optimizer refines an initial guess toward a locally optimal open or closed loop trajectory that tracks the chosen reference while minimizing a quadratic cost: 

J = Σₜ ℓ(xₜ, uₜ) + ℓ_T(x_T) 

with standard quadratic tracking costs and positive-definite weights Q, R, Q_T. At each Newton iteration: 

Linearize dynamics along the current trajectory to obtain time-varying Aₜ, Bₜ. 

Form the quadratic approximation of the cost (gradients qₜ, rₜ). 

Solve a finite horizon affine LQR subproblem, yielding feedback gains Kₜ and feed-forward terms σₜ. 

Perform Armijo back tracking line search on step size. 

Update trajectory (open-loop or closed loop feedback form). 

Declare convergence when the descent direction norm falls below a tight tolerance. 

Tracking controllers 

Once an optimized reference (x*, u*) is available, two families of feedback controllers are implemented: 

LQR tracking: Linearize the nonlinear dynamics along the reference; compute a time varying finite horizon LQR gain sequence; apply uₜ = uₜ + Kₜ(xₜ − xₜ). Tested with perturbed initial conditions. 

MPC tracking: At each time step, linearize the dynamics over a short prediction horizon; solve a finite horizon LQR problem; apply only the first control action; advance the nonlinear plant. One variant supports box constraints on states and inputs (hard clipping); another is unconstrained and is used with the quasi-static reference. 

Visualization 

Comprehensive comparison plots: reference trajectories (smooth / quasistatic), optimized vs. reference trajectories, closed loop tracking (LQR and MPC) with error signals, and descent/cost histories of the Newton method. An animated GIF of MPC state trajectories and a kinematic animation of the double pendulum under LQR feedback are generated. 
