"""The unseen-topology events keep every bus supplied and really change the grid."""
import pytest


@pytest.mark.parametrize("case", ["case33", "case57"])
def test_candidate_switches_keep_grid_connected(case):
    pytest.importorskip("pandapower")
    import pandapower.topology as top
    from scripts.generate_topology_shift import candidate_switches
    from src.processing.cases import load_network

    net = load_network(case)
    base_in = net.line.in_service.copy()
    cands = candidate_switches(net)
    assert cands, "no candidate topology"
    assert (net.line.in_service == base_in).all(), "candidate search must leave the network unchanged"
    for closed, opened in cands[:10]:
        n = load_network(case)
        n.line.loc[closed, "in_service"] = True
        n.line.loc[opened, "in_service"] = False
        assert len(top.unsupplied_buses(n)) == 0
        assert not (n.line.in_service == base_in).all()
