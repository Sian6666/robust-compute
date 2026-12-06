from robustcompute.evaluation.hotpotqa import (
    score_hotpotqa,
    token_f1_hotpotqa,
)


TESTS = [
    (
        "Arthur's Magazine",
        "Arthur's Magazine",
    ),
    (
        "Richard Nixon",
        "President Richard Nixon",
    ),
    (
        "Badr Hari",
        "Badr Hari",
    ),
    (
        "2006",
        "2006",
    ),
    (
        "6.7 km",
        "6.213 km long",
    ),
]


def main():

    for prediction, truth in TESTS:

        em = score_hotpotqa(
            prediction,
            truth,
        )

        f1 = token_f1_hotpotqa(
            prediction,
            truth,
        )

        print("=" * 70)
        print(f"Prediction: {prediction}")
        print(f"Truth:      {truth}")
        print(f"EM:         {em:.3f}")
        print(f"F1:         {f1:.3f}")


if __name__ == "__main__":
    main()