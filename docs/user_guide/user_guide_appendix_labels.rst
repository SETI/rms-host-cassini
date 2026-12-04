===================================
Appendix: Corrections to Label Text
===================================

Some PDS3 labels of the Cassini archive hold text that the strict method of the PDS3
label parser refuses. Each host corrects these defects in the text of a product label
before it parses it, so that every current label of its instrument parses with the
strict method. A correction changes only the text that has the defect, and a label
without the defect is parsed as it is written. The labels of an index and of its
supplement are never corrected.

:meth:`oops.host.Host.from_file` also tries these corrections: when it cannot parse a
label as it is written, it parses it again with each host's corrections, and the host
whose corrections make the label readable, and that then recognizes it, reads the file.

The count given for each correction below is the number of current labels whose first
defect is that one, in a scan of all of them; a label can have more than one defect.

ISS
===

A pointer to a file in the volume's label directory, given as a path
    232,524 raw labels of the COISS_2xxx volumes, such as ``N1601512976_1.LBL`` of
    COISS_2049, give such a pointer, which PDS3 does not allow, and many give three:

    .. code-block:: text

       ^DESCRIPTION = "../../label/vicar2.txt"
       ^STRUCTURE = "../../label/tlmtab.fmt"
       ^LINE_PREFIX_STRUCTURE = "../../label/prefix3.fmt"

    The host keeps the file name alone, which PDS3 also looks for in the volume's label
    directory.

A blank in place of the leading zero of a day
    110,185 calibrated labels of the COISS_2xxx volumes, such as
    ``N1454725799_1_CALIB.LBL`` of COISS_2001, write the creation time this way:

    .. code-block:: text

       PRODUCT_CREATION_TIME = 2019-06- 9T09:58:43

    The host writes the zero.

An unquoted N/A
    133 raw and 133 calibrated labels of the COISS_2xxx volumes, such as
    ``N1463528225_2.LBL`` of COISS_2002, give:

    .. code-block:: text

       MISSING_LINES = N/A

    The host quotes it, as ``"N/A"``.

The second line of a raw description after a calibrated description
    54 calibrated labels, 50 of the COISS_2xxx volumes and 4 of the COISS_1xxx volumes,
    such as ``N1431946322_3_CALIB.LBL`` of COISS_1008, hold a line of the raw label's
    two-line ``DESCRIPTION`` after the closing quote of the calibrated ``DESCRIPTION``:

    .. code-block:: text

         CALIBRATION_STAGE = '10'
       "
             header. Finalized using N1431946322_2.IMG."

    The host deletes the line.

The raw description as a second string after a calibrated description
    168 calibrated labels of the COISS_2xxx volumes, such as
    ``N1640662528_3_CALIB.LBL`` of COISS_2059, hold the raw label's description as a
    second quoted string after the closing quote of the calibrated ``DESCRIPTION``:

    .. code-block:: text

         CALIBRATION_STAGE = '10'
       "
           "Extended header missing. Predicted values used to populate
           header.DSN gap truncation. Finalized using N1640662528_2.IMG."

    The host joins the two strings into one.

The day number 000
    The raw and calibrated labels of ``N1444745852_1`` in COISS_1008 give a date whose
    day number no calendar has:

    .. code-block:: text

       EARTH_RECEIVED_START_TIME = 0000-000T00:00:00.000

    The host quotes the value, so that it is read as text.

UVIS
====

A comma after a number at the end of a line
    Two labels of COUVIS_0042, ``FUV2013_069_22_35.LBL`` and ``HSP2013_069_22_34.LBL``,
    end a line this way:

    .. code-block:: text

       RIGHT_ASCENSION           = 182.089,

    The host deletes the comma.

VIMS
====

An unquoted N/A inside a set
    189,658 labels, such as ``v1295207538_1.lbl`` of COVIMS_0001, give:

    .. code-block:: text

       GAIN_MODE_ID                     = (N/A, LOW)

    The host quotes it, as ``"N/A"``.

A comment that continues onto the next line
    76,403 labels, such as ``v1481842120_1_048.lbl`` of COVIMS_0005, open a comment on
    the line of a value and close it on the next line, which no PDS3 parser accepts,
    because a PDS3 comment ends on the line where it starts:

    .. code-block:: text

       SNAPSHOT_MODE_FLAG               = OFF/* IR high resolution,
                                            IR low resolution, Visible (degree K) */

    The host joins the two lines of the comment.
