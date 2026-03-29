import argparse

from cmapdataset import (
	CMapDatasetAllegro,
	CMapDatasetBarrett,
	CMapDatasetShadowHand,
)


def build_parser() -> argparse.ArgumentParser:
	parser = argparse.ArgumentParser(
		description="Load CMap dataset with selected hand model and run one sample."
	)
	parser.add_argument(
		"--hand_type",
		type=str,
		required=True,
		choices=["shadowhand", "allegro", "barrett"],
		help="Hand type to use.",
	)
	parser.add_argument("--cmap_path", type=str, required=True, help="Path to cmap .pt file.")
	parser.add_argument("--object_path", type=str, required=True, help="Root path of object meshes.")
	parser.add_argument("--pc_path", type=str, required=True, help="Path to object point-cloud .pt file.")
	parser.add_argument("--split_json_path", type=str, required=True, help="Path to split json file.")
	parser.add_argument("--urdf_path", type=str, required=True, help="Path to hand URDF file.")
	parser.add_argument("--part_path", type=str, required=True, help="Path to hand mesh/part folder.")
	parser.add_argument("--hand_scale", type=float, default=1.0, help="Scale applied to hand model.")
	parser.add_argument(
		"--sample_idx",
		type=int,
		default=0,
		help="Dataset index to run once. It will trigger mesh export in __getitem__.",
	)
	return parser


def build_dataset(args: argparse.Namespace):
	common_kwargs = dict(
		cmap_path=args.cmap_path,
		object_path=args.object_path,
		pc_path=args.pc_path,
		urdf_path=args.urdf_path,
		part_path=args.part_path,
		split_json_path=args.split_json_path,
		hand_scale=args.hand_scale,
	)

	if args.hand_type == "shadowhand":
		return CMapDatasetShadowHand(**common_kwargs)
	if args.hand_type == "allegro":
		return CMapDatasetAllegro(**common_kwargs)
	return CMapDatasetBarrett(**common_kwargs)


def main() -> None:
	parser = build_parser()
	args = parser.parse_args()

	dataset = build_dataset(args)
	print(f"hand_type={args.hand_type}, dataset_size={len(dataset)}")

	if len(dataset) == 0:
		raise ValueError("Dataset is empty after filtering by hand_type.")
	if args.sample_idx < 0 or args.sample_idx >= len(dataset):
		raise IndexError(
			f"sample_idx out of range: {args.sample_idx}, valid range is [0, {len(dataset) - 1}]"
		)

	dataset[args.sample_idx]
	print("Finished. Exported files: test-hand.ply, test-object.ply")


if __name__ == "__main__":
	main()
