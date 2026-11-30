"""Prepare the frozen three-seed holdout baseline without training an ablation."""
from pair_data import partition
import validate_pair as val


def main():
    rows = sorted(partition()[2], key=lambda row: row["clip_id"])
    model, sha = val.ev.weights("baseline")
    expected = dict(split="validation", protocol="july", codec=val.ev.july.CODEC,
                    batch=val.BATCH, roots=list(val.ROOTS), cohort_sha256=val.hash_json(rows),
                    manifest_sha256=val.ev.digest(val.ev.MANIFEST))
    directory = val.HERE / "validation"
    path = directory / "protocol.json"
    if path.exists():
        config = val.read(path)
        if any(config.get(k) != v for k, v in expected.items()) or config["weights"]["baseline"] != sha:
            raise ValueError("Existing validation cache belongs to a different experiment.")
    else:
        config = dict(**expected, weights={"baseline": sha})
        val.ev.save(path, config)
    val.sample(rows, config, {"baseline": model}, directory)


if __name__ == "__main__":
    main()
