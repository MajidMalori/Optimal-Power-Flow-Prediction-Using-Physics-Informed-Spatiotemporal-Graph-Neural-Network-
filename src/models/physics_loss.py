"""
Physics-informed loss terms for power-flow / AC-OPF prediction.

Three differentiable penalties (all quantities in per unit of the case's S_base):

1. Power balance (equality), Eq. (3.8):
       S_i = V_i * conj(sum_j Y_ij V_j)  must equal  S_gen,i - S_load,i
   PF task: the injections come from the solved targets.
   OPF task: the generation is the model's own predicted dispatch.
2. Voltage limits (inequality), Eq. (3.10):  V_min <= |V_i| <= V_max
3. Branch thermal limits (inequality), Eq. (3.11):  max(|S_from|, |S_to|) <= S_max

Branch flows use the full pi-model of every branch (MATPOWER's branch model):

    I_from = y_ff V_from + y_ft V_to,   I_to = y_tf V_from + y_tt V_to
    S_from = V_from conj(I_from),       S_to = V_to conj(I_to)

with (y_ff, y_ft, y_tf, y_tt) taken from pandapower for every topology
(``branch_y``), so line charging, transformer taps / phase shifts and parallel
branches are all exact. Datasets generated before this was added have no
``branch_y``; for them the series-only approximation ``-Y_bus[f, t]`` is used
and a warning is printed once.

Every sample uses the Ybus of its own topology (index 0 = base network,
k > 0 = switched topology k), selected with one batched gather.
"""

import warnings

import torch
from torch import nn, Tensor


class PhysicsLoss(nn.Module):
    """Weighted sum of the three constraint penalties.

    Args:
        ybus:            Base-topology admittance matrix [N, N] (complex, p.u.)
        branch_from:     From-bus index per branch [L]
        branch_to:       To-bus index per branch [L]
        branch_max_s_pu: Thermal limit per branch [L] (p.u.)
        contingencies:   Admittance matrices of the switched topologies [K-1, N, N]
        branch_y:        Pi-model admittances per topology [K, L, 4] (complex), optional
        v_min, v_max:    Voltage limits (p.u.)
        lambda_*:        Weights of the three penalties
    """

    def __init__(
        self,
        ybus: Tensor,
        branch_from: Tensor,
        branch_to: Tensor,
        branch_max_s_pu: Tensor,
        contingencies: Tensor = None,
        branch_y: Tensor = None,
        v_min: float = 0.90,
        v_max: float = 1.10,
        lambda_power: float = 0.1,
        lambda_voltage: float = 0.01,
        lambda_branch: float = 0.01,
        relative_power: bool = False,
    ):
        super().__init__()
        if contingencies is not None and contingencies.numel() > 0:
            ystack = torch.cat([ybus.unsqueeze(0), contingencies.to(ybus.dtype)], dim=0)
        else:
            ystack = ybus.unsqueeze(0)
        self.register_buffer("ybus_stack", ystack)                 # [K, N, N] complex
        self.register_buffer("branch_from", branch_from.long())    # [L]
        self.register_buffer("branch_to", branch_to.long())        # [L]
        self.register_buffer("branch_max_s_pu", branch_max_s_pu.float())  # [L]

        self.exact_branches = branch_y is not None and branch_y.numel() > 0
        if self.exact_branches:
            if branch_y.shape[0] != ystack.shape[0]:
                raise ValueError(f"branch_y has {branch_y.shape[0]} topologies, Ybus stack has {ystack.shape[0]}")
            self.register_buffer("branch_y", branch_y.to(ystack.dtype))   # [K, L, 4]
        else:
            self.branch_y = None
            if branch_from.numel() > 0:
                warnings.warn("PhysicsLoss: no per-branch admittances in this dataset; branch flows use the "
                              "series-only approximation. Regenerate the data for exact flows.", stacklevel=2)

        self.v_min = v_min
        self.v_max = v_max
        self.lambda_power = lambda_power
        self.lambda_voltage = lambda_voltage
        self.lambda_branch = lambda_branch
        self.relative_power = relative_power

    # Back-compat names used elsewhere in the code base.
    @property
    def ybus_base(self) -> Tensor:
        return self.ybus_stack[0]

    @property
    def contingencies(self) -> Tensor:
        return self.ybus_stack[1:]

    # ------------------------------------------------------------- helpers
    @staticmethod
    def _as_batch(vm_pred: Tensor, va_pred: Tensor, num_nodes: int):
        if vm_pred.dim() == 1:
            return vm_pred.reshape(-1, num_nodes), va_pred.reshape(-1, num_nodes)
        return vm_pred, va_pred

    def _topology_index(self, topology_ids: Tensor) -> Tensor:
        tid = topology_ids.long().reshape(-1)
        # Unknown ids (e.g. a stale dataset) fall back to the base network.
        return torch.where(tid < self.ybus_stack.shape[0], tid, torch.zeros_like(tid))

    def _reconstruct_complex_voltage(self, vm_pred: Tensor, va_pred: Tensor) -> Tensor:
        """Complex bus voltages from |V| (stored as deviation from 1 p.u.) and angle (rad)."""
        dtype = self.ybus_stack.dtype
        return (vm_pred + 1.0).to(dtype) * torch.exp(1j * va_pred.to(dtype))

    def _bus_injections(self, v: Tensor, tid: Tensor):
        y = self.ybus_stack[tid]                                   # [B, N, N]
        s = v * torch.conj(torch.bmm(y, v.unsqueeze(-1)).squeeze(-1))
        return s.real.float(), s.imag.float()

    @staticmethod
    def _net_injection_targets(targets: Tensor, p_gen_pred: Tensor = None, q_gen_pred: Tensor = None):
        """Net injections the voltages must reproduce (p.u.).
        Target columns: 0/1 load P/Q, 2/3 ext grid, 4/5 conventional, 6/7 renewable."""
        if p_gen_pred is not None and q_gen_pred is not None:
            return p_gen_pred.float() - targets[..., 0], q_gen_pred.float() - targets[..., 1]
        p = targets[..., 2] + targets[..., 4] + targets[..., 6] - targets[..., 0]
        q = targets[..., 3] + targets[..., 5] + targets[..., 7] - targets[..., 1]
        return p, q

    def branch_flows(self, v: Tensor, tid: Tensor) -> Tensor:
        """Apparent power max(|S_from|, |S_to|) per branch [B, L] (p.u.)."""
        f, t = self.branch_from, self.branch_to
        vf, vt = v[:, f], v[:, t]
        if self.exact_branches:
            by = self.branch_y[tid]                                # [B, L, 4]
            i_f = by[..., 0] * vf + by[..., 1] * vt
            i_t = by[..., 2] * vf + by[..., 3] * vt
            return torch.maximum(torch.abs(vf * torch.conj(i_f)), torch.abs(vt * torch.conj(i_t))).float()
        y_series = -self.ybus_stack[tid][:, f, t]                  # [B, L]
        return torch.abs(vf * torch.conj(y_series * (vf - vt))).float()

    # --------------------------------------------------------------- losses
    def power_balance_loss(self, v_complex: Tensor, targets: Tensor, topology_ids: Tensor,
                           p_gen_pred: Tensor = None, q_gen_pred: Tensor = None) -> Tensor:
        B, N = v_complex.shape
        if targets.dim() == 2:
            targets = targets.reshape(B, N, -1)
        p_calc, q_calc = self._bus_injections(v_complex, self._topology_index(topology_ids))
        p_ref, q_ref = self._net_injection_targets(targets, p_gen_pred, q_gen_pred)
        err = torch.mean((p_calc - p_ref) ** 2) + torch.mean((q_calc - q_ref) ** 2)
        if self.relative_power:
            # Mismatch relative to the size of the injections, so the term has the
            # same scale on a 10 MVA feeder and a 4,000 MW transmission case.
            scale = torch.mean(targets[..., 0] ** 2 + targets[..., 1] ** 2).detach()
            err = err / (scale + 1e-6)
        return err

    def voltage_limit_loss(self, vm_pred: Tensor) -> Tensor:
        vm_abs = vm_pred + 1.0
        over = torch.relu(vm_abs - self.v_max)
        under = torch.relu(self.v_min - vm_abs)
        return torch.mean(over ** 2) + torch.mean(under ** 2)

    def branch_capacity_loss(self, v_complex: Tensor, topology_ids: Tensor) -> Tensor:
        if self.branch_from.numel() == 0:
            return v_complex.real.new_zeros(())
        s = self.branch_flows(v_complex, self._topology_index(topology_ids))
        return torch.mean(torch.relu(s - self.branch_max_s_pu.unsqueeze(0)) ** 2)

    def forward(self, vm_pred: Tensor, va_pred: Tensor, targets: Tensor, topology_ids: Tensor,
                p_gen_pred: Tensor = None, q_gen_pred: Tensor = None) -> dict:
        """All three penalties. For the OPF task pass the predicted bus dispatch
        (``p_gen_pred``, ``q_gen_pred``, p.u.)."""
        N = self.ybus_stack.shape[-1]
        vm_pred, va_pred = self._as_batch(vm_pred, va_pred, N)
        B = vm_pred.shape[0]
        if p_gen_pred is not None:
            p_gen_pred, q_gen_pred = p_gen_pred.reshape(B, N), q_gen_pred.reshape(B, N)
        v = self._reconstruct_complex_voltage(vm_pred, va_pred)

        loss_power = self.power_balance_loss(v, targets, topology_ids, p_gen_pred, q_gen_pred)
        loss_voltage = self.voltage_limit_loss(vm_pred)
        loss_branch = self.branch_capacity_loss(v, topology_ids)
        total = (self.lambda_power * loss_power + self.lambda_voltage * loss_voltage
                 + self.lambda_branch * loss_branch)
        return {
            "physics_loss": total,
            "power_balance_loss": loss_power.detach(),
            "voltage_limit_loss": loss_voltage.detach(),
            "branch_capacity_loss": loss_branch.detach(),
        }

    @torch.no_grad()
    def evaluate_constraints(self, vm_pred: Tensor, va_pred: Tensor, targets: Tensor, topology_ids: Tensor,
                             p_tol: float = 0.005, p_gen_pred: Tensor = None, q_gen_pred: Tensor = None) -> dict:
        """Counts of satisfied constraints, evaluated on the *predicted* state.

        For the OPF task pass the predicted dispatch: the balance is then checked
        against what the model itself proposes, not against the true dispatch.
        ``p_tol`` is the per-bus mismatch tolerance in p.u.
        """
        N = self.ybus_stack.shape[-1]
        vm_pred, va_pred = self._as_batch(vm_pred, va_pred, N)
        B = vm_pred.shape[0]
        if targets.dim() == 2:
            targets = targets.reshape(B, N, -1)
        if p_gen_pred is not None:
            p_gen_pred, q_gen_pred = p_gen_pred.reshape(B, N), q_gen_pred.reshape(B, N)
        tid = self._topology_index(topology_ids)
        v = self._reconstruct_complex_voltage(vm_pred, va_pred)

        p_calc, q_calc = self._bus_injections(v, tid)
        p_ref, q_ref = self._net_injection_targets(targets, p_gen_pred, q_gen_pred)
        p_ok = (p_calc - p_ref).abs() < p_tol
        q_ok = (q_calc - q_ref).abs() < p_tol

        vm_abs = vm_pred + 1.0
        v_ok = (vm_abs >= self.v_min) & (vm_abs <= self.v_max)

        if self.branch_from.numel():
            s_ok = self.branch_flows(v, tid) <= self.branch_max_s_pu.unsqueeze(0)
        else:
            s_ok = torch.ones(B, 0, dtype=torch.bool, device=v.device)

        feasible = p_ok.all(1) & q_ok.all(1) & v_ok.all(1) & s_ok.all(1)
        return {
            "p_satisfied": int(p_ok.sum()),
            "q_satisfied": int(q_ok.sum()),
            "v_satisfied": int(v_ok.sum()),
            "s_satisfied": int(s_ok.sum()),
            "total_p_q": B * N,
            "total_v": B * N,
            "total_s": B * s_ok.shape[1],
            "feasible_samples": int(feasible.sum()),
            "total_samples": B,
        }
