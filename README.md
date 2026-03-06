*The project was completed as part of the [HardML](https://karpov.courses/ml-hard) course by
[karpov.courses](https://karpov.courses/). The project, as well as the entire course, was
successfully completed with the highest grade
([certificate](https://lab.karpov.courses/certificate/d22be6be-aa1f-4f8a-a6f0-8dc4546b11de/en/)).*

# Uplift-modeling module
Some of the assignments completed as a part of "Uplift-modeling" module of [HardML](https://karpov.courses/ml-hard) course by [karpov.courses](https://karpov.courses/).


## Content
* ***uplift-tree.py*** is an implementation of an uplift-tree with the DeltaDeltaP partitioning criterion. 
DeltaDeltaP is expressed as $\Delta = |\tau_{left} - \tau_{right}|$,
where $\tau_{node} = \frac{\sum_{i\in node} Y_i T_i}{\sum_{i\in node} T_i} - \frac{\sum_{i\in node} Y_i (1 - T_i)}{\sum_{i\in node} (1 - T_i)}$
* **featurelib/** implements a calculation of new features using the given library format. 
The task demonstrates the development of a library to automate the calculation of features for a project.
    - ***featurelib.py*** module contains the given format of functions and classes that must be used 
    when creating specific implementations of methods for feature calculations.
    - ***features.py*** implements library for feature calculation.
    - ***data_config.py*** is an example of configs required to calculate specific features and transformations.
* **final_project/** is the final project of the module, wich consists of selecting a subset of store's customers for a marketing campaign.
Clients should be selected in such a way as to maximize the overall profit from the marketing campaign. 
During the campaign, selected customers will receive a discount on one of the store's products.
The decision to provide a discount is made based on the client's transaction data obtained during 
a previous marketing campaign conducted on a random subsample of customers.
