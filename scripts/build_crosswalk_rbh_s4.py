#!/usr/bin/env python3.9
"""Build RBH ortholog_id -> Niederhuth Table S4 gene-ID crosswalk maps."""
from __future__ import annotations

import argparse
import csv
import gzip
import os
import re
import shutil
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

REPO = Path(__file__).resolve().parents[1]
DIAMOND_BIN = Path(os.environ.get("DIAMOND_BIN", str(REPO / "data/ref/crosswalk/work/diamond")))

RAW = REPO / "data/ref/crosswalk/raw"
OUT_DIR = REPO / "data/ref/crosswalk"
LOG_MD = REPO / "data/logs/crosswalk_rbh_s4.md"
COMBINED = OUT_DIR / "rbh_to_s4_all.tsv.gz"
RBH_WIDE = REPO / "data/ref/orthology/rbh_ath_anchored/rbh_wide.tsv.gz"
THREADS = min(16, int(os.environ.get("CROSSWALK_THREADS", "16")))

TARGET_SPECIES = ("Bdi", "Esa", "Sbi", "Bol", "Fve")

JGI_DOWNLOADS = {
    "Esa_v1.gene.gff3.gz": "53112a7649607a1be0055923",
    "Esa_v1.protein_primary.fa.gz": "53112a7649607a1be0055921",
    "Esa_v1.annotation_info.txt": "585474087ded5e78cff8c469",
    "Sbi_v3.1.1.gene.gff3.gz": "592f5bc27ded5e4e5bbb8e93",
    "Sbi_v3.1.1.protein_primary.fa.gz": "592f5bc37ded5e4e5bbb8e95",
    "Sbi_v3.1.1.annotation_info.txt": "592f5bc37ded5e4e5bbb8e97",
    "Bol_capitata_v1.gene.gff3.gz": "585473e17ded5e78cff8c443",
    "Bol_capitata_v1.protein_primary.fa.gz": "585473e37ded5e78cff8c448",
    "Fve_v4.protein_primary.fa.gz": "605b8461a272c2ee75ae199f",
}

URL_DOWNLOADS = {
    "Bol_ensembl.BOL.gff3.gz": (
        "https://ftp.ensemblgenomes.ebi.ac.uk/pub/plants/release-60/gff3/"
        "brassica_oleracea/Brassica_oleracea.BOL.60.gff3.gz"
    ),
    "Bol_ensembl.BOL.pep.all.fa.gz": (
        "https://ftp.ensemblgenomes.ebi.ac.uk/pub/plants/release-60/fasta/"
        "brassica_oleracea/pep/Brassica_oleracea.BOL.pep.all.fa.gz"
    ),
    "Esa_ensembl.Eutsalg1_0.pep.all.fa.gz": (
        "https://ftp.ensemblgenomes.ebi.ac.uk/pub/plants/release-60/fasta/"
        "eutrema_salsugineum/pep/Eutrema_salsugineum.Eutsalg1_0.pep.all.fa.gz"
    ),
}


def _import_helpers():
    sys.path.insert(0, str(REPO / "scripts"))
    from track_5_4_gbm_axis import load_table_s4  # noqa: WPS433

    return load_table_s4


def strip_isoform(gene_id: str) -> str:
    prev = None
    g = gene_id.strip()
    while g != prev:
        prev = g
        g = re.sub(r"\.t\d+$", "", g)
        g = re.sub(r"\.p$", "", g)
        g = re.sub(r"\.v\d+\.\d+$", "", g)
        g = re.sub(r"\.a\d+$", "", g)
        g = re.sub(r"\.\d+$", "", g)
    return g


def load_rbh_ortholog_ids(path: Path, species: str) -> Set[str]:
    ids: Set[str] = set()
    with gzip.open(path, "rt", newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            val = (row.get(species) or "").strip()
            if val:
                ids.add(val)
    return ids


def write_map_tsv(path: Path, rows: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["rbh_id", "s4_id", "method", "notes"], delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def jgi_auth_header() -> str:
    token = os.environ.get("JGI_TOKEN", "").strip()
    if not token:
        return ""
    if not token.startswith("Bearer "):
        token = f"Bearer {token}"
    return token


def download_jgi(file_id: str, out_path: Path) -> bool:
    if out_path.is_file() and out_path.stat().st_size > 0:
        return True
    auth = jgi_auth_header()
    if not auth:
        print(f"SKIP JGI download (no JGI_TOKEN): {out_path.name}", file=sys.stderr)
        return False
    out_path.parent.mkdir(parents=True, exist_ok=True)
    partial = out_path.with_suffix(out_path.suffix + ".partial")
    cmd = [
        "curl",
        "-sS",
        "-L",
        "--fail",
        "--retry",
        "3",
        "--retry-delay",
        "5",
        "-H",
        f"Authorization: {auth}",
        "-o",
        str(partial),
        f"https://files-download.jgi.doe.gov/download_files/{file_id}/",
    ]
    try:
        subprocess.run(cmd, check=True, timeout=7200)
        partial.rename(out_path)
        return True
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        print(f"FAIL JGI {file_id}: {exc}", file=sys.stderr)
        partial.unlink(missing_ok=True)
        return False


def download_url(url: str, out_path: Path) -> bool:
    if out_path.is_file() and out_path.stat().st_size > 0:
        return True
    out_path.parent.mkdir(parents=True, exist_ok=True)
    partial = out_path.with_suffix(out_path.suffix + ".partial")
    cmd = ["curl", "-sS", "-L", "--fail", "--retry", "3", "-o", str(partial), url]
    try:
        subprocess.run(cmd, check=True, timeout=7200)
        partial.rename(out_path)
        return True
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        print(f"FAIL URL {url}: {exc}", file=sys.stderr)
        partial.unlink(missing_ok=True)
        return False


def fetch_dependencies(skip_download: bool) -> None:
    if skip_download:
        return
    RAW.mkdir(parents=True, exist_ok=True)
    for name, fid in JGI_DOWNLOADS.items():
        download_jgi(fid, RAW / name)
    for name, url in URL_DOWNLOADS.items():
        download_url(url, RAW / name)


def iter_fasta(path: Path) -> Iterable[Tuple[str, str]]:
    opener = gzip.open if str(path).endswith(".gz") else open
    name: Optional[str] = None
    seq_parts: List[str] = []
    with opener(path, "rt") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line.startswith(">"):
                if name is not None:
                    yield name, "".join(seq_parts)
                name = line[1:].split()[0]
                seq_parts = []
            elif name is not None:
                seq_parts.append(line.strip())
        if name is not None:
            yield name, "".join(seq_parts)


def write_fasta(path: Path, records: Iterable[Tuple[str, str]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w") as fh:
        for hdr, seq in records:
            fh.write(f">{hdr}\n")
            for i in range(0, len(seq), 60):
                fh.write(seq[i : i + 60] + "\n")
            n += 1
    return n


def extract_fasta_subset(src: Path, ids: Set[str], out: Path) -> int:
    """Write sequences whose header (or strip_isoform) is in ids."""
    want = set(ids)
    want.update(strip_isoform(x) for x in ids)
    records: List[Tuple[str, str]] = []
    for hdr, seq in iter_fasta(src):
        base = strip_isoform(hdr)
        if hdr in want or base in want:
            records.append((hdr, seq))
    return write_fasta(out, records)


def ensure_plain_fasta(path: Path, work_dir: Path, label: str) -> Path:
    """Diamond/makedb needs plain FASTA; decompress .gz to work_dir if needed."""
    if not str(path).endswith(".gz"):
        return path
    out = work_dir / f"{label}.fa"
    if out.is_file() and out.stat().st_size > 0:
        return out
    work_dir.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "rt") as src, out.open("w") as dst:
        shutil.copyfileobj(src, dst)
    return out


def find_diamond() -> str:
    if DIAMOND_BIN.is_file() and os.access(DIAMOND_BIN, os.X_OK):
        return str(DIAMOND_BIN)
    found = shutil.which("diamond")
    if found:
        return found
    raise RuntimeError(f"diamond not found; expected at {DIAMOND_BIN}")


def parse_blast_best(path: Path) -> Dict[str, Tuple[str, float]]:
    """query_id -> (best_subject_id, bitscore). outfmt 6: bitscore is col 6 (index 5)."""
    best: Dict[str, Tuple[str, float]] = {}
    with path.open() as fh:
        for line in fh:
            if not line or line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 6:
                continue
            qid, sid, bitscore = parts[0], parts[1], float(parts[5])
            prev = best.get(qid)
            if prev is None or bitscore > prev[1]:
                best[qid] = (sid, bitscore)
    return best


def diamond_rbh_map(
    query_fa: Path,
    subject_fa: Path,
    work_dir: Path,
    query_ids: Optional[Set[str]] = None,
    evalue: str = "1e-5",
) -> Dict[str, str]:
    """Reciprocal best hit via diamond blastp: query_id -> subject_id."""
    work_dir.mkdir(parents=True, exist_ok=True)
    if query_ids:
        qfa = work_dir / "query_subset.fa"
        if extract_fasta_subset(query_fa, query_ids, qfa) == 0:
            return {}
        query_fa = qfa
    query_fa = ensure_plain_fasta(query_fa, work_dir, "query_plain")
    subject_fa = ensure_plain_fasta(subject_fa, work_dir, "subject_plain")
    diamond = find_diamond()
    sdb = work_dir / "subject"
    qdb = work_dir / "query"
    out_fwd = work_dir / "fwd.tsv"
    out_rev = work_dir / "rev.tsv"
    fmt = ["--outfmt", "6", "qseqid", "sseqid", "pident", "length", "evalue", "bitscore"]
    for fa, db in ((subject_fa, sdb), (query_fa, qdb)):
        subprocess.run(
            [diamond, "makedb", "--in", str(fa), "-d", str(db)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    subprocess.run(
        [
            diamond,
            "blastp",
            "-q",
            str(query_fa),
            "-d",
            str(sdb),
            "-o",
            str(out_fwd),
            "--max-target-seqs",
            "5",
            "--evalue",
            evalue,
            "--threads",
            str(THREADS),
            *fmt,
        ],
        check=True,
    )
    fwd = parse_blast_best(out_fwd)
    subject_subset = work_dir / "subject_subset.fa"
    subj_ids = {sid for sid, _ in fwd.values()}
    rev_query = subject_fa
    if subj_ids:
        extract_fasta_subset(subject_fa, subj_ids, subject_subset)
        if subject_subset.is_file():
            rev_query = subject_subset
    subprocess.run(
        [
            diamond,
            "blastp",
            "-q",
            str(rev_query),
            "-d",
            str(qdb),
            "-o",
            str(out_rev),
            "--max-target-seqs",
            "5",
            "--evalue",
            evalue,
            "--threads",
            str(THREADS),
            *fmt,
        ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    rev = parse_blast_best(out_rev)
    rbh: Dict[str, str] = {}
    for qid, (sid, _) in fwd.items():
        back = rev.get(sid)
        if back and back[0] == qid:
            rbh[qid] = sid
    return rbh


def load_annotation_locus_map(path: Path) -> Dict[str, str]:
    """peptide/transcript token -> locusName (S4-style gene)."""
    mapping: Dict[str, str] = {}
    with path.open() as fh:
        header = fh.readline()
        if not header.startswith("#"):
            fh.seek(0)
        for line in fh:
            if not line.strip() or line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            locus = parts[1].strip()
            transcript = parts[2].strip()
            peptide = parts[3].strip() if len(parts) > 3 else ""
            gene_s4 = strip_isoform(locus)
            for tok in (locus, transcript, peptide):
                if tok:
                    mapping[tok] = gene_s4
                    mapping[strip_isoform(tok)] = gene_s4
    return mapping


def gff_gene_map(
    gff_path: Path,
    s4_ids: Set[str],
    id_keys: Tuple[str, ...] = ("ID", "Name", "locus_tag", "gene_id"),
) -> Dict[str, str]:
    """Feature tokens -> S4 gene id when resolvable."""
    gene_parent: Dict[str, str] = {}
    token_to_gene: Dict[str, str] = {}
    opener = gzip.open if str(gff_path).endswith(".gz") else open
    with opener(gff_path, "rt") as fh:
        for line in fh:
            if line.startswith("#") or "\tgene\t" not in line and "\tmRNA\t" not in line:
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9:
                continue
            attrs = parts[8]
            feat = parts[2]
            tokens: Dict[str, str] = {}
            for key in id_keys:
                m = re.search(rf"{key}=([^;]+)", attrs)
                if m:
                    tokens[key] = m.group(1)
            parent_m = re.search(r"Parent=([^;]+)", attrs)
            parent = parent_m.group(1) if parent_m else ""
            gene_id = ""
            if feat == "gene":
                gene_id = tokens.get("ID") or tokens.get("Name") or tokens.get("locus_tag") or ""
            elif parent:
                gene_id = gene_parent.get(parent, parent)
            if not gene_id:
                continue
            if feat == "gene":
                gid = tokens.get("ID", "")
                if gid:
                    gene_parent[gid] = gid
            s4 = strip_isoform(gene_id)
            if s4 not in s4_ids:
                # try without gene- prefix etc.
                for tok in tokens.values():
                    st = strip_isoform(tok.replace("gene-", ""))
                    if st in s4_ids:
                        s4 = st
                        break
            if s4 not in s4_ids:
                continue
            for tok in tokens.values():
                token_to_gene[tok] = s4
                token_to_gene[strip_isoform(tok)] = s4
    return token_to_gene


def esa_phytozome_gene_id(header: str) -> str:
    """Phytozome Esa pep header -> Thhalv*m.g."""
    tok = header.split()[0]
    tok = re.sub(r"\.t\d+$", "", tok)
    tok = re.sub(r"\.p$", "", tok)
    m = re.match(r"(Thhalv\d+m)\.g", tok)
    if m:
        return m.group(0) if tok.endswith(".g") else m.group(1) + ".g"
    return tok


@dataclass
class SpeciesResult:
    species: str
    method: str
    n_rbh: int = 0
    n_mapped: int = 0
    n_s4_hit: int = 0
    include: bool = False
    notes: str = ""
    rows: List[dict] = field(default_factory=list)

    @property
    def match_rate(self) -> float:
        return self.n_s4_hit / self.n_rbh if self.n_rbh else 0.0


def build_bdi(rbh_ids: Set[str], s4_ids: Set[str], work_dir: Path) -> SpeciesResult:
    res = SpeciesResult(species="Bdi", method="ensembl_to_phytozome_transform", n_rbh=len(rbh_ids))
    ann_path = RAW / "Bdi_v2.1.annotation_info.txt"
    locus_set: Set[str] = set()
    if ann_path.is_file():
        with ann_path.open() as fh:
            fh.readline()
            for line in fh:
                parts = line.split("\t")
                if len(parts) > 1:
                    locus_set.add(parts[1].strip())
    for rbh_id in sorted(rbh_ids):
        s4_id = ""
        notes = ""
        m = re.match(r"^BRADI_(.+?)v\d+$", rbh_id)
        if m:
            cand = "Bradi" + m.group(1)
            if cand in s4_ids:
                s4_id = cand
            elif cand in locus_set:
                s4_id = cand
                notes = "in_annotation_info"
            else:
                notes = "transform_miss"
        else:
            notes = "bad_id_format"
        if s4_id:
            res.n_mapped += 1
            if s4_id in s4_ids:
                res.n_s4_hit += 1
        res.rows.append(
            {"rbh_id": rbh_id, "s4_id": s4_id, "method": res.method, "notes": notes}
        )
    res.include = res.match_rate >= 0.5
    res.notes = f"transform BRADI_*vN -> Bradi*; {res.n_s4_hit}/{res.n_rbh} in S4"
    return res


def build_esa(rbh_ids: Set[str], s4_ids: Set[str], work_dir: Path) -> SpeciesResult:
    res = SpeciesResult(species="Esa", method="pending", n_rbh=len(rbh_ids))
    query_fa = REPO / "data/ref/orthofinder_inputs_brassicaceae5/Esa.fa"
    phyto_pep = RAW / "Esa_v1.protein_primary.fa.gz"
    ann = RAW / "Esa_v1.annotation_info.txt"
    gff = RAW / "Esa_v1.gene.gff3.gz"
    pep_to_s4: Dict[str, str] = {}

    if ann.is_file():
        pep_to_s4.update(load_annotation_locus_map(ann))
    if gff.is_file():
        pep_to_s4.update(gff_gene_map(gff, s4_ids))

    direct = 0
    for hdr, _ in iter_fasta(phyto_pep) if phyto_pep.is_file() else []:
        gid = esa_phytozome_gene_id(hdr)
        if gid in s4_ids:
            pep_to_s4[hdr] = gid
            pep_to_s4[strip_isoform(hdr)] = gid
            direct += 1

    blast_map: Dict[str, str] = {}
    if query_fa.is_file() and phyto_pep.is_file():
        blast_map = diamond_rbh_map(query_fa, phyto_pep, work_dir / "Esa_blast", query_ids=rbh_ids)
        res.method = "diamond_rbh_phytozome"
        if direct > 100:
            res.notes = f"phyto_pep Thhalv direct={direct}; "
    else:
        res.method = "gff_direct_only"
        res.notes = "missing pep for blast; "

    for rbh_id in sorted(rbh_ids):
        s4_id = ""
        notes = ""
        qkey = rbh_id
        if qkey in blast_map:
            subj = blast_map[qkey]
            s4_id = pep_to_s4.get(subj) or pep_to_s4.get(strip_isoform(subj)) or esa_phytozome_gene_id(subj)
            notes = "blast_rbh"
        if not s4_id or s4_id not in s4_ids:
            if s4_id and s4_id not in s4_ids:
                notes = (notes + ";s4_miss").strip(";")
            s4_id = ""
        if s4_id:
            res.n_mapped += 1
            res.n_s4_hit += 1
        res.rows.append({"rbh_id": rbh_id, "s4_id": s4_id, "method": res.method, "notes": notes})
    res.include = res.match_rate >= 0.5
    res.notes += f"{res.n_s4_hit}/{res.n_rbh} RBH orthologs map to S4"
    return res


def build_sbi(rbh_ids: Set[str], s4_ids: Set[str], work_dir: Path) -> SpeciesResult:
    res = SpeciesResult(species="Sbi", method="diamond_rbh_phytozome", n_rbh=len(rbh_ids))
    query_fa = REPO / "data/ref/assemblies/Sbi/raw/Sbi_NCBIv3.protein.faa.gz"
    phyto_pep = RAW / "Sbi_v3.1.1.protein_primary.fa.gz"
    ann = RAW / "Sbi_v3.1.1.annotation_info.txt"
    pep_to_s4: Dict[str, str] = {}
    if ann.is_file():
        pep_to_s4.update(load_annotation_locus_map(ann))

    blast_map: Dict[str, str] = {}
    if query_fa.is_file() and phyto_pep.is_file():
        blast_map = diamond_rbh_map(query_fa, phyto_pep, work_dir / "Sbi_blast", query_ids=rbh_ids)

    for rbh_id in sorted(rbh_ids):
        s4_id = ""
        notes = ""
        if rbh_id in blast_map:
            subj = blast_map[rbh_id]
            s4_id = pep_to_s4.get(subj) or pep_to_s4.get(strip_isoform(subj), "")
            if not s4_id:
                s4_id = strip_isoform(subj)
            notes = "blast_rbh"
        if s4_id and s4_id not in s4_ids:
            notes += ";s4_miss"
            s4_id = ""
        if s4_id:
            res.n_mapped += 1
            res.n_s4_hit += 1
        res.rows.append({"rbh_id": rbh_id, "s4_id": s4_id, "method": res.method, "notes": notes})
    res.include = res.match_rate >= 0.5
    res.notes = f"NCBI XP -> Phytozome Sobic.*; {res.n_s4_hit}/{res.n_rbh} in S4"
    return res


def build_bol(rbh_ids: Set[str], s4_ids: Set[str], work_dir: Path) -> SpeciesResult:
    res = SpeciesResult(species="Bol", method="ensembl_direct", n_rbh=len(rbh_ids))
    query_fa = REPO / "data/ref/orthofinder_inputs_brassicaceae5/Bol.fa"
    ens_pep = RAW / "Bol_ensembl.BOL.pep.all.fa.gz"
    ens_gff = RAW / "Bol_ensembl.BOL.gff3.gz"
    cap_pep = RAW / "Bol_capitata_v1.protein_primary.fa.gz"
    cap_gff = RAW / "Bol_capitata_v1.gene.gff3.gz"

    pep_to_s4: Dict[str, str] = {}
    if ens_gff.is_file():
        pep_to_s4.update(gff_gene_map(ens_gff, s4_ids))

    # Ensembl pep headers often carry Bo* gene ids
    if ens_pep.is_file():
        for hdr, _ in iter_fasta(ens_pep):
            tok = strip_isoform(hdr.split()[0])
            if tok in s4_ids:
                pep_to_s4[hdr] = tok
                pep_to_s4[strip_isoform(hdr)] = tok

    blast_map: Dict[str, str] = {}
    target_pep = ens_pep if ens_pep.is_file() else cap_pep
    target_label = "ensembl" if ens_pep.is_file() else "phytozome_capitata"
    if query_fa.is_file() and target_pep.is_file():
        blast_map = diamond_rbh_map(query_fa, target_pep, work_dir / "Bol_blast", query_ids=rbh_ids)
        res.method = f"diamond_rbh_{target_label}"

    if cap_gff.is_file() and not pep_to_s4:
        pep_to_s4.update(gff_gene_map(cap_gff, s4_ids))

    for rbh_id in sorted(rbh_ids):
        s4_id = ""
        notes = ""
        if rbh_id in blast_map:
            subj = blast_map[rbh_id]
            s4_id = pep_to_s4.get(subj) or pep_to_s4.get(strip_isoform(subj), "")
            if not s4_id:
                cand = strip_isoform(subj.split()[0])
                if cand in s4_ids:
                    s4_id = cand
            notes = f"blast_{target_label}"
        if s4_id and s4_id not in s4_ids:
            notes += ";s4_miss"
            s4_id = ""
        if s4_id:
            res.n_mapped += 1
            res.n_s4_hit += 1
        res.rows.append({"rbh_id": rbh_id, "s4_id": s4_id, "method": res.method, "notes": notes})

    res.include = res.match_rate >= 0.5
    if not res.include:
        res.notes = (
            f"TO1000 S4 (Bo*) vs Ensembl BOL / Phytozome capitata v1.0; "
            f"only {res.n_s4_hit}/{res.n_rbh} ({res.match_rate:.1%}) — annotation mismatch likely"
        )
    else:
        res.notes = f"{res.n_s4_hit}/{res.n_rbh} in S4 via {res.method}"
    return res


def build_fve(rbh_ids: Set[str], s4_ids: Set[str], work_dir: Path) -> SpeciesResult:
    res = SpeciesResult(species="Fve", method="blocked_v1_hybrid", n_rbh=len(rbh_ids))
    query_fa = REPO / "data/ref/orthofinder_inputs_U19/Fve.fa"
    if not query_fa.is_file():
        query_fa = REPO / "data/ref/orthofinder_inputs_rosids5/Fve.fa"

    v4_pep = RAW / "Fve_v4.protein_primary.fa.gz"
    blast_map: Dict[str, str] = {}
    if v4_pep.is_file() and query_fa.is_file():
        try:
            blast_map = diamond_rbh_map(query_fa, v4_pep, work_dir / "Fve_blast", query_ids=rbh_ids)
            res.method = "diamond_rbh_v4_pep"
        except Exception as exc:
            res.notes = f"blast failed: {exc}"

    for rbh_id in sorted(rbh_ids):
        s4_id = ""
        notes = "no_v1_hybrid_map"
        subj = blast_map.get(rbh_id, "")
        if subj:
            # v4 FvH4 IDs cannot map to gene*-v1.0-hybrid without positional lift
            notes = f"rbh_to_v4={strip_isoform(subj)};no_s4_bridge"
        res.rows.append({"rbh_id": rbh_id, "s4_id": s4_id, "method": res.method, "notes": notes})

    res.include = False
    res.notes = (
        "RBH uses FvH4 v4.0.a2; S4 uses gene*-v1.0-hybrid. "
        "No v1.0-hybrid annotation on JGI — cross-annotation map not attempted. "
        f"0/{res.n_rbh} S4 hits."
    )
    return res


def write_combined(results: List[SpeciesResult]) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with gzip.open(COMBINED, "wt", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["species", "rbh_id", "s4_id", "method", "notes"],
            delimiter="\t",
            lineterminator="\n",
        )
        writer.writeheader()
        for res in results:
            for row in res.rows:
                writer.writerow({"species": res.species, **row})
    return COMBINED


def write_summary_log(results: List[SpeciesResult]) -> None:
    LOG_MD.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# RBH ortholog_id → Table S4 crosswalk",
        "",
        f"**Updated:** {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "",
        f"RBH source: `{RBH_WIDE.relative_to(REPO)}`",
        "",
        "## Per-species summary",
        "",
        "| species | n_rbh | n_s4_hit | match_rate | method | decision | notes |",
        "|---------|-------|----------|------------|--------|----------|-------|",
    ]
    for r in results:
        decision = "INCLUDE" if r.include else "EXCLUDE"
        lines.append(
            f"| {r.species} | {r.n_rbh:,} | {r.n_s4_hit:,} | {r.match_rate:.1%} | {r.method} | "
            f"**{decision}** | {r.notes} |"
        )
    lines.extend(
        [
            "",
            "## STATUS",
            "",
            "JGI tape requests **660288** and **660174** are **ready** "
            "(see `data/logs/tape_poll_20260805.md`; expires ~2026-08-17/18). "
            "Sbi TF fetch not started — download when needed.",
            "",
            "## Outputs",
            "",
            f"- Combined: `{COMBINED.relative_to(REPO)}`",
        ]
    )
    for r in results:
        p = OUT_DIR / f"{r.species}_rbh_to_s4.tsv"
        lines.append(f"- {r.species}: `{p.relative_to(REPO)}`")
    lines.append("")
    LOG_MD.write_text("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build RBH -> Table S4 crosswalk maps")
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--species", nargs="*", default=list(TARGET_SPECIES))
    args = parser.parse_args()

    fetch_dependencies(skip_download=args.skip_download)
    load_table_s4 = _import_helpers()
    gene_classes, _ = load_table_s4()
    work_dir = REPO / "data/ref/crosswalk/work"
    work_dir.mkdir(parents=True, exist_ok=True)

    builders = {
        "Bdi": build_bdi,
        "Esa": build_esa,
        "Sbi": build_sbi,
        "Bol": build_bol,
        "Fve": build_fve,
    }
    results: List[SpeciesResult] = []
    for sp in args.species:
        if sp not in builders:
            print(f"Unknown species: {sp}", file=sys.stderr)
            continue
        rbh_ids = load_rbh_ortholog_ids(RBH_WIDE, sp)
        s4_ids = set(gene_classes.get(sp, {}))
        print(f"=== {sp}: {len(rbh_ids)} RBH ids, {len(s4_ids)} S4 genes ===")
        res = builders[sp](rbh_ids, s4_ids, work_dir)
        out_path = OUT_DIR / f"{sp}_rbh_to_s4.tsv"
        write_map_tsv(out_path, res.rows)
        print(f"  {sp}: {res.n_s4_hit}/{res.n_rbh} ({res.match_rate:.1%}) -> {out_path.name} [{res.include}]")
        results.append(res)

    write_combined(results)
    write_summary_log(results)
    print(f"Wrote {COMBINED} and {LOG_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
