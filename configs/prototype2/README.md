# Frozen OCC/IND grouping

`raise_occ8_ind16_v1.json` is an exact byte copy of the public mapping in the
`RAISE_OCC_IND_grouping_v1` preparation package dated 2026-11-29. Its SHA256 is
`89cc4a8c5aceee53f3d9705e39e2c9dacd0776c74471c1629a3ad1fbe74ae740`.
It contains public code labels, group membership, and the original ordered
531-code OCC and 266-code IND domains supplied by the researcher. It contains
no person records, observed frequencies, private hints, or model parameters.

The preparation used these public IPUMS sources:

- [2018 occupation codes](https://usa.ipums.org/usa/volii/occ2018.shtml).
- [2022 industry codes](https://usa.ipums.org/usa/volii/ind2022.shtml).
- [2022 industry code CSV](https://usa.ipums.org/usa/resources/volii/2022-industry-code-list.csv).
- [Industry special-code conventions](https://usa.ipums.org/usa/volii/13indus.shtml).

The map has eight OCC groups and sixteen IND groups. N/A (0), the special code
9920, and military codes each retain separate groups. All six utilities codes
join the transportation/warehousing/utilities industry group. Public source
codes absent from the frozen vocabulary are not added. Counts describe possible
codes, not people.

The JSON's preparation status is preserved as part of the pinned artifact. Each
new run separately checks this exact map against the actual schema, retains that
validation report, and stops on any mismatch. Grouping does not change B's fine
output vocabulary. Its benefit is an experimental question, not an established
property of the map.
