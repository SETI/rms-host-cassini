===================================
Appendix: Corrections to Label Text
===================================

Some PDS3 labels of Cassini products hold text that the strict method of the PDS3
label parser refuses. Each host corrects these defects in the text of a product label
before it parses it, so that every current label of its instrument parses with the
strict method. A correction changes only the text that has the defect, and a label
without the defect is parsed as it is written. The labels of an index and of its
supplement are never corrected.

:meth:`oops.host.Host.from_file` also tries these corrections: when it cannot parse a
label as it is written, it parses it again with each host's corrections, and the host
whose corrections make the label readable, and that then recognizes it, reads the file.

ISS
===

A pointer to a file in the volume's label directory, given as a path
    A raw label can give such a pointer, which PDS3 does not allow, and can give three:

    .. code-block:: text

       ^DESCRIPTION = "../../label/vicar2.txt"
       ^STRUCTURE = "../../label/tlmtab.fmt"
       ^LINE_PREFIX_STRUCTURE = "../../label/prefix3.fmt"

    The host keeps the file name alone, which PDS3 also looks for in the volume's label
    directory.

A blank in place of the leading zero of a day
    A calibrated label can write the creation time this way:

    .. code-block:: text

       PRODUCT_CREATION_TIME = 2019-06- 9T09:58:43

    The host writes the zero.

An unquoted N/A
    A label can give:

    .. code-block:: text

       MISSING_LINES = N/A

    The host quotes it, as ``"N/A"``.

The second line of a raw description after a calibrated description
    A calibrated label can hold a line of the raw label's two-line ``DESCRIPTION``
    after the closing quote of the calibrated ``DESCRIPTION``:

    .. code-block:: text

         CALIBRATION_STAGE = '10'
       "
             header. Finalized using N1431946322_2.IMG."

    The host deletes the line.

The raw description as a second string after a calibrated description
    A calibrated label can hold the raw label's description as a second quoted string
    after the closing quote of the calibrated ``DESCRIPTION``:

    .. code-block:: text

         CALIBRATION_STAGE = '10'
       "
           "Extended header missing. Predicted values used to populate
           header.DSN gap truncation. Finalized using N1640662528_2.IMG."

    The host joins the two strings into one.

The day number 000
    A label can give a date whose day number no calendar has:

    .. code-block:: text

       EARTH_RECEIVED_START_TIME = 0000-000T00:00:00.000

    The host quotes the value, so that it is read as text.

UVIS
====

A comma after a number at the end of a line
    A label can end a line this way:

    .. code-block:: text

       RIGHT_ASCENSION           = 182.089,

    The host deletes the comma.

VIMS
====

An unquoted N/A inside a set
    A label can give:

    .. code-block:: text

       GAIN_MODE_ID                     = (N/A, LOW)

    The host quotes it, as ``"N/A"``.

A comment that continues onto the next line
    A label can open a comment on the line of a value and close it on the next line, which no PDS3 parser accepts,
    because a PDS3 comment ends on the line where it starts:

    .. code-block:: text

       SNAPSHOT_MODE_FLAG               = OFF/* IR high resolution,
                                            IR low resolution, Visible (degree K) */

    The host joins the two lines of the comment.
