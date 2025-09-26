import numpy as np

def ApplyInsertion(tour1):
    """
    Perform the insertion operation on the given tour.
    
    Parameters:
    tour1 (list or np.ndarray): The original tour.
    
    Returns:
    np.ndarray: The new tour after applying insertion.
    """
    n = len(tour1)
    
    # Randomly select two distinct indices
    i1, i2 = np.random.choice(n, 2, replace=False)
    
    # Sort indices to apply the correct logic
    if i1 < i2:
        tour2 = np.concatenate([tour1[:i1], tour1[i1+1:i2+1], [tour1[i1]], tour1[i2+1:]])
    else:
        tour2 = np.concatenate([tour1[:i2+1], [tour1[i1]], tour1[i2+1:i1], tour1[i1+1:]])
    
    return tour2.copy()

def ApplyReversion(tour1):
    """
    Perform the reversion operation on the given tour.

    Parameters:
    tour1 (list or np.ndarray): The original tour.

    Returns:
    np.ndarray: The new tour after applying reversion.
    """
    n = len(tour1)
    
    # Randomly select two distinct indices
    i1, i2 = np.random.choice(n, 2, replace=False)
    
    # Ensure i1 is the smaller and i2 is the larger index
    i1, i2 = min(i1, i2), max(i1, i2)
    
    # Reverse the subsequence between i1 and i2
    tour2 = np.copy(tour1)
    tour2[i1:i2+1] = tour1[i1:i2+1][::-1]
    
    return tour2.copy()

def ApplySwap(tour1):
    """
    Perform the swap operation on the given tour.

    Parameters:
    tour1 (list or np.ndarray): The original tour.

    Returns:
    np.ndarray: The new tour after applying the swap.
    """
    n = len(tour1)
    
    # Randomly select two distinct indices
    i1, i2 = np.random.choice(n, 2, replace=False)
    
    # Swap the elements at i1 and i2
    tour2 = np.copy(tour1)
    tour2[i1], tour2[i2] = tour1[i2], tour1[i1]
    
    return tour2.copy()

def Apply2Swap(tour1):
    """
    Perform the swap operation on the given tour, swapping only consecutive values.

    Parameters:
    tour1 (list or np.ndarray): The original tour.

    Returns:
    np.ndarray: The new tour after applying the swap.
    """
    n = len(tour1)
    
    # Randomly select a starting index for the swap
    i1 = np.random.randint(0, n - 1)  # Ensure i1 is in range [0, n-2]
    i2 = i1 + 1  # The consecutive index
    
    # Swap the elements at i1 and i2
    tour2 = np.copy(tour1)
    tour2[i1], tour2[i2] = tour1[i2], tour1[i1]
    
    return tour2.copy()



def Mask(solution):
    #Apply a random mask to the solution using NumPy.
    mask = np.random.choice([0, 1], size=len(solution))
    return np.where(mask == 1, 1 - solution, solution).copy()


def OneMinus_x(solution):
    #Apply the 1-x transformation using NumPy
    return np.array(1 - solution).copy()
