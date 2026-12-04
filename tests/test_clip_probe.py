from clip_probe import folds


def test_all_crops_of_a_photo_share_a_fold_and_every_fold_is_used():
    photos = [str(number // 3) for number in range(60)]  # 20 photos, 3 crops each
    assigned = folds(photos)
    assert all(len({f for p, f in zip(photos, assigned) if p == photo}) == 1 for photo in photos)
    assert sorted(set(assigned)) == [0, 1, 2, 3, 4]
    assert assigned == folds(photos)  # the same every time
