"""Live capture (software-only): build CICFlowMeter-style flows from packets.

Reads a pcap file (or, with scapy's sniff, a live interface where permission
allows) and converts packets into the 20 flow features used by the synthetic
LEF-IDS model, so captured traffic can be scored by the same pipeline.
Capture needs root/capture permission on the user's machine; reading a pcap
(e.g. exported from Wireshark/tshark) needs none.
"""
import numpy as np
from collections import defaultdict

def _flags(pkt):
    try: return int(pkt["TCP"].flags)
    except Exception: return 0

def packets_to_flows(packets):
    """Group packets by direction-normalised 5-tuple and compute flow features."""
    flows = {}
    for pkt in packets:
        try:
            ip = pkt["IP"]; proto = int(ip.proto)
            sport = int(pkt.sport) if hasattr(pkt, "sport") else 0
            dport = int(pkt.dport) if hasattr(pkt, "dport") else 0
        except Exception:
            continue
        a, b = (ip.src, sport), (ip.dst, dport)
        key = (a, b, proto) if a <= b else (b, a, proto)
        f = flows.setdefault(key, {"t": [], "fwd_len": [], "bwd_len": [],
                                   "syn": 0, "ack": 0, "psh": 0, "rst": 0,
                                   "init_win": 0, "initiator": a})
        fwd = (a == f["initiator"])
        ln = len(bytes(pkt))
        (f["fwd_len"] if fwd else f["bwd_len"]).append(ln)
        f["t"].append(float(pkt.time))
        fl = _flags(pkt)
        f["syn"] += bool(fl & 0x02); f["ack"] += bool(fl & 0x10)
        f["psh"] += bool(fl & 0x08); f["rst"] += bool(fl & 0x04)
        if fwd and f["init_win"] == 0:
            try: f["init_win"] = int(pkt["TCP"].window)
            except Exception: pass
    out = []
    for f in flows.values():
        t = sorted(f["t"]); dur = max(t[-1]-t[0], 1e-6) if len(t) > 1 else 1e-6
        nf, nb = len(f["fwd_len"]), len(f["bwd_len"])
        total_len = sum(f["fwd_len"]) + sum(f["bwd_len"])
        iats = np.diff(t) if len(t) > 1 else np.array([0.0])
        row = {
            "flow_duration": dur, "total_fwd_packets": nf, "total_bwd_packets": nb,
            "total_len_fwd_packets": sum(f["fwd_len"]), "total_len_bwd_packets": sum(f["bwd_len"]),
            "fwd_packet_len_mean": np.mean(f["fwd_len"]) if nf else 0.0,
            "bwd_packet_len_mean": np.mean(f["bwd_len"]) if nb else 0.0,
            "flow_bytes_per_sec": total_len/dur, "flow_packets_per_sec": (nf+nb)/dur,
            "flow_iat_mean": float(np.mean(iats)), "flow_iat_std": float(np.std(iats)),
            "fwd_iat_mean": float(np.mean(iats)), "syn_flag_count": f["syn"],
            "ack_flag_count": f["ack"], "psh_flag_count": f["psh"], "rst_flag_count": f["rst"],
            "down_up_ratio": (nb/nf) if nf else 0.0,
            "average_packet_size": total_len/max(nf+nb, 1),
            "init_win_bytes_forward": f["init_win"],
            "min_seg_size_forward": min(f["fwd_len"]) if nf else 0,
        }
        out.append(row)
    return out

def read_pcap_flows(path):
    from scapy.all import rdpcap
    return packets_to_flows(rdpcap(path))

def capture_live_flows(interface, timeout=30):
    """Live capture; requires capture permission (root) on the host."""
    from scapy.all import sniff
    return packets_to_flows(sniff(iface=interface, timeout=timeout))
