import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

# Font settings
plt.rcParams['font.size'] = 12

class TwoRouteNetwork:
    """Two-route network day-to-day dynamics"""

    def __init__(self, total_demand=100):
        """
        Parameters:
        -----------
        total_demand : float
            Total demand (total number of users)
        """
        self.Q = total_demand  # Total demand

        # Route 1 cost function: c1(x) = 10 + 0.5*x
        # Route 2 cost function: c2(x) = 20 + 0.1*x
        self.c1 = lambda x: 10 + 0.5 * x
        self.c2 = lambda x: 20 + 0.1 * x

    def cost_difference(self, x1):
        """Cost difference c1(x1) - c2(Q-x1)"""
        x2 = self.Q - x1
        return self.c1(x1) - self.c2(x2)

    def nash_equilibrium(self):
        """Calculate Nash equilibrium"""
        # Solve c1(x1*) = c2(Q - x1*)
        # 10 + 0.5*x1 = 20 + 0.1*(Q - x1)
        # 10 + 0.5*x1 = 20 + 0.1*Q - 0.1*x1
        # 0.6*x1 = 10 + 0.1*Q
        x1_star = (10 + 0.1 * self.Q) / 0.6
        return x1_star

    def smith_dynamics(self, x1, dt=0.1, adjustment_speed=0.5):
        """
        Smith dynamics: dx1/dt = adjustment_speed * (x2 - x1) if c1 > c2

        Parameters:
        -----------
        x1 : float
            Current number of users on route 1
        dt : float
            Time step
        adjustment_speed : float
            Adjustment speed
        """
        x2 = self.Q - x1
        cost_diff = self.cost_difference(x1)

        # Users move from high-cost route to low-cost route
        # If c1 > c2, users move from route 1 to route 2 (dx1 < 0)
        dx1 = -adjustment_speed * cost_diff * dt

        # Constraint: 0 <= x1 <= Q
        x1_new = np.clip(x1 + dx1, 0, self.Q)

        return x1_new

    def simulate(self, x1_initial, T=100, dt=0.1, adjustment_speed=0.5):
        """
        Run simulation

        Parameters:
        -----------
        x1_initial : float
            Initial number of users on route 1
        T : float
            Simulation time
        dt : float
            Time step
        adjustment_speed : float
            Adjustment speed

        Returns:
        --------
        t_history : array
            Time history
        x1_history : array
            Route 1 user count history
        c1_history : array
            Route 1 cost history
        c2_history : array
            Route 2 cost history
        """
        n_steps = int(T / dt)
        t_history = np.zeros(n_steps)
        x1_history = np.zeros(n_steps)
        c1_history = np.zeros(n_steps)
        c2_history = np.zeros(n_steps)

        x1 = x1_initial

        for i in range(n_steps):
            t_history[i] = i * dt
            x1_history[i] = x1
            c1_history[i] = self.c1(x1)
            c2_history[i] = self.c2(self.Q - x1)

            x1 = self.smith_dynamics(x1, dt, adjustment_speed)

        return t_history, x1_history, c1_history, c2_history


def create_animation(network, x1_initial, filename='traffic_dynamics.gif'):
    """
    Create day-to-day dynamics animation

    Parameters:
    -----------
    network : TwoRouteNetwork
        Network object
    x1_initial : float
        Initial number of users on route 1
    filename : str
        Output filename
    """
    # Run simulation
    t_hist, x1_hist, c1_hist, c2_hist = network.simulate(
        x1_initial, T=50, dt=0.2, adjustment_speed=0.8
    )

    # Nash equilibrium
    x1_star = network.nash_equilibrium()

    # Setup figure
    fig = plt.figure(figsize=(14, 8))

    # Left side: Network diagram
    ax_network = plt.subplot(1, 2, 1)
    ax_network.set_xlim(0, 10)
    ax_network.set_ylim(0, 10)
    ax_network.axis('off')
    ax_network.set_title('Road Network', fontsize=16, fontweight='bold')

    # Right side: Time series graph
    ax_time = plt.subplot(1, 2, 2)
    ax_time.set_xlabel('Days', fontsize=12)
    ax_time.set_ylabel('Users / Cost', fontsize=12)
    ax_time.set_title('Day-to-Day Dynamics (Smith dynamics)', fontsize=14, fontweight='bold')
    ax_time.grid(True, alpha=0.3)

    # Initialize
    def init():
        ax_network.clear()
        ax_network.set_xlim(0, 10)
        ax_network.set_ylim(0, 10)
        ax_network.axis('off')
        return []

    # Animation update
    def update(frame):
        ax_network.clear()
        ax_network.set_xlim(0, 10)
        ax_network.set_ylim(0, 10)
        ax_network.axis('off')
        ax_network.set_title('Road Network', fontsize=16, fontweight='bold')

        # Current state
        x1 = x1_hist[frame]
        x2 = network.Q - x1
        c1 = c1_hist[frame]
        c2 = c2_hist[frame]
        day = int(t_hist[frame] / 0.2)

        # Origin and destination
        origin = (1, 5)
        dest = (9, 5)

        # Route 1 (upper)
        route1_mid = (5, 7.5)
        # Route 2 (lower)
        route2_mid = (5, 2.5)

        # Draw routes
        # Route 1
        arrow1_width = 2 + x1 / 20
        arrow1 = FancyArrowPatch(
            origin, route1_mid,
            arrowstyle='->', mutation_scale=20,
            linewidth=arrow1_width, color='blue', alpha=0.6
        )
        ax_network.add_patch(arrow1)
        arrow1b = FancyArrowPatch(
            route1_mid, dest,
            arrowstyle='->', mutation_scale=20,
            linewidth=arrow1_width, color='blue', alpha=0.6
        )
        ax_network.add_patch(arrow1b)

        # Route 2
        arrow2_width = 2 + x2 / 20
        arrow2 = FancyArrowPatch(
            origin, route2_mid,
            arrowstyle='->', mutation_scale=20,
            linewidth=arrow2_width, color='red', alpha=0.6
        )
        ax_network.add_patch(arrow2)
        arrow2b = FancyArrowPatch(
            route2_mid, dest,
            arrowstyle='->', mutation_scale=20,
            linewidth=arrow2_width, color='red', alpha=0.6
        )
        ax_network.add_patch(arrow2b)

        # Nodes
        ax_network.plot(*origin, 'ko', markersize=20, zorder=5)
        ax_network.plot(*dest, 'ko', markersize=20, zorder=5)
        ax_network.text(origin[0]-0.5, origin[1], 'Origin', fontsize=12, ha='right', va='center')
        ax_network.text(dest[0]+0.5, dest[1], 'Dest', fontsize=12, ha='left', va='center')

        # Information display
        info_text = f'Day {day}\n\n' + \
                   f'Route 1 (Blue):\n' + \
                   f'  Users: {x1:.1f}\n' + \
                   f'  Cost: {c1:.1f} min\n\n' + \
                   f'Route 2 (Red):\n' + \
                   f'  Users: {x2:.1f}\n' + \
                   f'  Cost: {c2:.1f} min\n\n'

        if abs(c1 - c2) < 0.5:
            info_text += 'Nash Equilibrium Reached'
            box_color = 'lightgreen'
        else:
            info_text += f'Cost Diff: {abs(c1-c2):.1f} min'
            box_color = 'lightyellow'

        # Information box
        box = FancyBboxPatch(
            (0.2, 0.2), 3, 4,
            boxstyle="round,pad=0.1",
            edgecolor='black', facecolor=box_color,
            alpha=0.8, linewidth=2
        )
        ax_network.add_patch(box)
        ax_network.text(1.7, 2.5, info_text, fontsize=11,
                       va='center', ha='center', family='monospace')

        # Update time series graph
        ax_time.clear()
        ax_time.set_xlabel('Days', fontsize=12)
        ax_time.set_ylabel('Value', fontsize=12)
        ax_time.set_title('Day-to-Day Dynamics (Smith dynamics)',
                         fontsize=14, fontweight='bold')
        ax_time.grid(True, alpha=0.3)

        # Plot data (up to current frame)
        days = t_hist[:frame+1] / 0.2
        ax_time.plot(days, x1_hist[:frame+1], 'b-', linewidth=2,
                    label='Route 1 Users', marker='o', markersize=3)
        ax_time.plot(days, network.Q - x1_hist[:frame+1], 'r-', linewidth=2,
                    label='Route 2 Users', marker='s', markersize=3)
        ax_time.plot(days, c1_hist[:frame+1], 'b--', linewidth=2,
                    label='Route 1 Cost', alpha=0.7)
        ax_time.plot(days, c2_hist[:frame+1], 'r--', linewidth=2,
                    label='Route 2 Cost', alpha=0.7)

        # Nash equilibrium lines
        ax_time.axhline(y=x1_star, color='blue', linestyle=':',
                       linewidth=1.5, alpha=0.5, label='Equilibrium Users')
        ax_time.axhline(y=network.c1(x1_star), color='gray', linestyle=':',
                       linewidth=1.5, alpha=0.5, label='Equilibrium Cost')

        ax_time.legend(loc='upper right', fontsize=9)
        ax_time.set_xlim(0, max(days))
        ax_time.set_ylim(0, max(network.Q, max(c1_hist)) * 1.1)

        return []

    # Create animation
    n_frames = len(t_hist)
    ani = animation.FuncAnimation(
        fig, update, frames=n_frames, init_func=init,
        blit=False, interval=100, repeat=True
    )

    # Save
    print(f"Creating animation... ({n_frames} frames)")
    ani.save(filename, writer='pillow', fps=10, dpi=100)
    print(f"Saved: {filename}")

    plt.close()


def plot_static_comparison(network):
    """Create static comparison plots"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: Cost functions
    x1_range = np.linspace(0, network.Q, 100)
    c1_range = [network.c1(x1) for x1 in x1_range]
    c2_range = [network.c2(network.Q - x1) for x1 in x1_range]

    x1_star = network.nash_equilibrium()

    axes[0].plot(x1_range, c1_range, 'b-', linewidth=2, label='Route 1 Cost')
    axes[0].plot(x1_range, c2_range, 'r-', linewidth=2, label='Route 2 Cost')
    axes[0].axvline(x=x1_star, color='green', linestyle='--',
                    linewidth=2, label=f'Nash Equilibrium (x1*={x1_star:.1f})')
    axes[0].set_xlabel('Route 1 Users', fontsize=12)
    axes[0].set_ylabel('Cost (min)', fontsize=12)
    axes[0].set_title('Route Costs and Nash Equilibrium', fontsize=14, fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Right: Convergence from multiple initial values
    axes[1].set_xlabel('Days', fontsize=12)
    axes[1].set_ylabel('Route 1 Users', fontsize=12)
    axes[1].set_title('Convergence from Different Initial Values', fontsize=14, fontweight='bold')
    axes[1].grid(True, alpha=0.3)

    initial_values = [10, 30, 50, 70, 90]
    for x1_init in initial_values:
        t, x1, _, _ = network.simulate(x1_init, T=30, dt=0.2)
        days = t / 0.2
        axes[1].plot(days, x1, linewidth=2, label=f'Initial={x1_init}', alpha=0.7)

    axes[1].axhline(y=x1_star, color='green', linestyle='--',
                    linewidth=2, label=f'Equilibrium ({x1_star:.1f})')
    axes[1].legend()

    plt.tight_layout()
    plt.savefig('/mnt/user-data/outputs/traffic_equilibrium_analysis.png',
                dpi=150, bbox_inches='tight')
    print("Static analysis plot saved: traffic_equilibrium_analysis.png")
    plt.close()


if __name__ == "__main__":
    # Create network
    network = TwoRouteNetwork(total_demand=100)

    print("=== Two-Route Network Analysis ===")
    print(f"Total demand: {network.Q} users")
    print(f"Route 1 cost function: c1(x) = 10 + 0.5x")
    print(f"Route 2 cost function: c2(x) = 20 + 0.1x")

    x1_star = network.nash_equilibrium()
    x2_star = network.Q - x1_star
    c_star = network.c1(x1_star)

    print(f"\nNash Equilibrium:")
    print(f"  Route 1 users: {x1_star:.2f}")
    print(f"  Route 2 users: {x2_star:.2f}")
    print(f"  Equilibrium cost: {c_star:.2f} min")

    # Create static analysis plot
    print("\nCreating static analysis plot...")
    plot_static_comparison(network)

    # Create animation
    print("\nCreating animation...")
    print("Initial condition: 90 users on Route 1 (starting from unequal state)")
    create_animation(network, x1_initial=90,
                    filename='/mnt/user-data/outputs/traffic_dynamics.gif')

    print("\nComplete!")
    print("Output files:")
    print("  - traffic_dynamics.gif (animation)")
    print("  - traffic_equilibrium_analysis.png (static analysis)")
