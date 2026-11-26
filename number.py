"""Train and evaluate the NumPy MLP on sklearn's 8x8 digits dataset."""
import argparse

from digits_mlp import LR, MAX_EPOCHS, PATIENCE, SEED, save_params, train


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lr", type=float, default=LR, help="learning rate")
    parser.add_argument("--epochs", type=int, default=MAX_EPOCHS,
                        help="maximum number of epochs")
    parser.add_argument("--patience", type=int, default=PATIENCE,
                        help="epochs without val improvement before stopping")
    parser.add_argument("--seed", type=int, default=SEED,
                        help="weight initialisation seed")
    parser.add_argument("--quiet", action="store_true",
                        help="suppress per-epoch output")
    parser.add_argument("--save", type=str, default=None,
                        help="save trained weights to this .npz file")
    args = parser.parse_args()

    result = train(lr=args.lr, max_epochs=args.epochs, patience=args.patience,
                   seed=args.seed, verbose=not args.quiet)
    if args.save:
        save_params(args.save, result.params, best_epoch=result.best_epoch)
        print("saved model to", args.save)


if __name__ == "__main__":
    main()
