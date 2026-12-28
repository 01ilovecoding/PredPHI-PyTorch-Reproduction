
def explain_feature(index):
    if index < 156:
        entity = "Phage"
        local_index = index
    else:
        entity = "Host"
        local_index = index - 156

    if local_index < 30:
        group = "CHONS"
        position = local_index
        summary = position // 5
        element = position % 5

        elements = ["C", "H", "O", "N", "S"]
        feature = elements[element]

        summaries = ["Mean", "Max", "Min", "Std", "Variance", "Median"]

        return entity, group, summaries[summary], feature

    else:
        group = "AAC"
        position = local_index - 30
        summary = position // 21
        amino_acid = position % 21

        amino_acids = list("ACDEFGHIKLMNPQRSTVWY*")
        summaries = ["Mean", "Max", "Min", "Std", "Variance", "Median"]

        return entity, group, summaries[summary], amino_acids[amino_acid]


indices = [280, 192, 194, 190, 191, 189, 285, 284, 64, 289, 283]

for i in indices:
    entity, group, summary, feature = explain_feature(i)
    print(f"Feature {i}: {entity} | {group} | {summary} | {feature}")
