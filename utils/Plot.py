def add_corr(pear, spear, ax):
    ax.annotate(
        "$r =$\n $\\rho =$",
        xy=(0.13, 0.985),
        xycoords="axes fraction",
        ha="right",
        va="top",
        # fontproperties=arial_italic,
    )
    ax.annotate(
        f"${pear:.2f}$\n${spear:.2f}$",
        xy=(0.15, 0.985),
        xycoords="axes fraction",
        ha="left",
        va="top",
        # fontproperties=arial_italic,
    )