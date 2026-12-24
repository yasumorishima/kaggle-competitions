# The Overlooked Fund
### Donations that go to the pets most likely to still be waiting after 100 days

**Live demo:** https://yasumorishima.github.io/overlooked-fund/ · **Code:** https://github.com/yasumorishima/kaggle-competitions/tree/claude/kaggriculture-cloud-check-hbq2ii/petfinder-fur-good · **Notebook:** Overlooked Fund: who will wait · **Video:** [LINK]

## The problem
On PetFinder.my's historical data, 28% of listed pets were still not adopted after 100 days. They keep needing food, vaccines and treatment, but a donor browsing a page of pets has no way to know which ones those will be. A "Donate Now" button treats them all the same.

The Overlooked Fund changes one thing. A supporter picks an amount, and the gift is split towards the pets whose profiles say they are likely to wait. A sponsor can match those gifts.

## What we built
A website with four parts. It works on a phone and needs no account.

* **Give.** Choose an amount and see at once which pets it reaches and what it pays for. Checkout is simulated: no card is asked for.
* **Rescuers.** Fill in a short form and get the chance that this pet will still be waiting after 100 days, with the answers that moved it.
* **Sponsors.** A match pool, and a calculator where every assumption can be changed.
* **How it works.** The test results and the limits, in plain words.

All pets and shelters in the demo are invented. We never read the live PetFinder.my site.

## The model
We trained a small gradient-boosted tree model on the 14,993 profiles of the *PetFinder.my Adoption Prediction* data. It predicts one thing: not adopted after 100 days. It uses only what a rescuer can type into a form. We left out the state and the exact breed, so money never follows a postcode.

The same rescuer often lists many similar pets, so a random split would flatter the model. All tests keep each of the 5,595 rescuers entirely in training or entirely in test, and all intervals resample rescuers.

| Model | AUC on unseen rescuers |
|---|---|
| Age bands only | 0.643 (0.626 to 0.658) |
| Logistic regression, form fields | 0.638 (0.621 to 0.655) |
| **Small GBDT, form fields (ours)** | **0.736 (0.722 to 0.747)** |
| GBDT with state and breed (not used) | 0.751 (0.737 to 0.763) |
| Control: shuffled labels | 0.488 |

Leaving out state and breed costs about 0.015. The percentages can be shown as they are: predicted and real rates differ by 1.2 points on average across ten groups.

## Does the money land better?
This is the question that matters. Suppose gifts can go to one pet in five. How many of the chosen pets really were still waiting after 100 days?

| Rule | Share still waiting |
|---|---|
| Random pick | 29% (26 to 32) |
| Oldest first | 40% (38 to 43) |
| **The rule our site uses** | **52% (49 to 55)** |
| Raw prediction | 55% (51 to 58) |

The site does not use the raw prediction, and that is deliberate. Photos, text and the name help the prediction, but a rescuer could leave them out to look needier. So the site scores every pet with those answers set to the same values. That costs about 3 points and removes the reason to post a thin profile. The gain over "oldest first" is still 9 to 14 points.

## Who pays, and how the money moves
1. **Supporters** give once or monthly. Each gift goes to up to four pets, in proportion to the chance of waiting and to what is missing from the goal.
2. **Sponsors**, such as pet food brands and clinics, fund a match pool. They see which care was paid for.
3. **Payout.** In a live version a payment provider would send the money to each rescuer's own account. Gifts, the sponsor pool and payouts are simulated in the demo.

No pet gets more than its goal. If all goals are met, nothing is charged.

**Against abuse:** matching stops at RM 50 per supporter a day. In the demo that limit is kept in the browser; a live version must enforce it on the server, with verified rescuers. Other answers on the form, such as age, can still be given falsely, so a shelter should confirm a pet before it receives money.

## Cost per 1,000 active users
The site is static files and the model (about 80 KB) runs on the visitor's device.

| Per month, 1,000 users | RM |
|---|---|
| Hosting (free static hosting) | 0 |
| Running the model | 0 |
| Gifts: 1.5% give RM 20 (assumed) | 300 |
| Sponsor match at 50% (assumed) | 150 |
| Payment fees: 3% + RM 1 a gift (assumed) | −24 |
| **Reaches rescuers** | **426** |

The giving rate, average gift, match and fees are our assumptions, not measurements. A live version would also need a small server for payments and accounts, which is not in this table.

## Does it work reliably?
A test compares the browser model with the notebook on 200 random profiles (largest gap 0.000002). Other tests check that no money is lost in a split, no pet goes over its goal, the match limit holds, and that photos and text cannot move money.

## What we do not know
* The data is from one site and is years old. The model must be refitted before real use.
* "Not adopted after 100 days" may include pets adopted elsewhere.
* We do not know whether showing the chance makes people give more. That needs a test with real visitors.
* The tool shows what the model saw. It does not claim that a better profile shortens the wait.
* For 341 profiles without a photo the model is weaker (AUC 0.63).
