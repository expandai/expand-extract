"""Synthetic business documents with exact labels, in the Extract Index request format.

Fifteen kinds of document (invoices, purchase orders, quotes, credit notes, delivery notes, receipts, hotel and flight
bookings, shipping notices, timesheets, payslips, bank statements, utility bills, event tickets, meeting e-mails) in six
languages and eight locales, rendered in five layouts with boilerplate and distractors around the labelled values.

Each row is {"id", "source": "synth", "request": {"state", "fields"[, "reference_date"]}, "gold", "meta"}. Every gold
value can be read off the printed text: text = an exact substring; number = a written number, a sum or difference of at
most 3 written numbers, or a count <= 20; date/time/datetime = common written forms (English month names, dd.mm.yyyy,
dd/mm/yyyy, ISO, "14:30", "2:30 PM", relative words with a reference date); duration = written in English units
("30 days", "2h 35m") or the difference of two written dates/times. About a fifth of the requested fields are ones the
document does not state (gold null).

Pure stdlib and deterministic: row i depends only on (seed, i). The released models' training data holds
generate(15000, seed=0) (build.py drops the "meta" key).

CLI: python -m expand_extract.data.synth --n 15000 --seed 0 --out synth.jsonl.gz
"""
from __future__ import annotations

import datetime as dt
import gzip
import json
import math
import random
import re
from dataclasses import dataclass, field

# --------------------------------------------------------------------------- labels
LANGS = ("en", "de", "fr", "es", "nl", "it")
_LABEL_TABLE = """
invoice|Invoice|Rechnung|Facture|Factura|Factuur|Fattura
purchase_order|Purchase Order|Bestellung|Bon de commande|Orden de compra|Inkooporder|Ordine d'acquisto
quote|Quotation|Angebot|Devis|Presupuesto|Offerte|Preventivo
credit_note|Credit Note|Gutschrift|Avoir|Nota de crédito|Creditnota|Nota di credito
delivery_note|Delivery Note|Lieferschein|Bon de livraison|Albarán|Pakbon|Documento di trasporto
receipt|Receipt|Kassenbon|Ticket de caisse|Ticket de compra|Kassabon|Scontrino
number|No.|Nr.|N°|N.º|Nr.|N.
date|Date|Datum|Date|Fecha|Datum|Data
due_date|Due date|Fällig am|Échéance|Vencimiento|Vervaldatum|Scadenza
supplier|Supplier|Lieferant|Fournisseur|Proveedor|Leverancier|Fornitore
customer|Customer|Kunde|Client|Cliente|Klant|Cliente
customer_no|Customer no.|Kundennr.|N° client|N.º cliente|Klantnr.|Cod. cliente
order_ref|Your order ref.|Ihre Bestellnr.|Votre réf. commande|Su pedido|Uw ordernr.|Vs. ordine
vat_id|VAT ID|USt-IdNr.|N° TVA|NIF|Btw-nr.|P. IVA
description|Description|Bezeichnung|Désignation|Descripción|Omschrijving|Descrizione
qty|Qty|Menge|Qté|Cant.|Aantal|Q.tà
unit_price|Unit price|Einzelpreis|Prix unit.|Precio unit.|Stukprijs|Prezzo unit.
amount|Amount|Betrag|Montant|Importe|Bedrag|Importo
subtotal|Subtotal|Zwischensumme|Sous-total HT|Base imponible|Subtotaal|Imponibile
tax|VAT|MwSt.|TVA|IVA|BTW|IVA
total|Total|Gesamtbetrag|Total TTC|Total|Totaal|Totale
discount|Discount|Rabatt|Remise|Descuento|Korting|Sconto
shipping|Shipping|Versand|Frais de port|Envío|Verzendkosten|Spedizione
payment_terms|Payment terms|Zahlungsbedingungen|Conditions de paiement|Condiciones de pago|Betalingstermijn|Termini di pagamento
payment_method|Payment method|Zahlungsart|Mode de paiement|Forma de pago|Betaalwijze|Metodo di pagamento
delivery_date|Delivery date|Liefertermin|Date de livraison|Fecha de entrega|Leverdatum|Data di consegna
valid_until|Valid until|Gültig bis|Valable jusqu'au|Válido hasta|Geldig tot|Valido fino al
contact|Contact|Ansprechpartner|Contact|Contacto|Contactpersoon|Referente
order_time|Order placed|Bestellt am|Commande passée le|Pedido realizado|Besteld op|Ordine effettuato
cashier|Cashier|Kassierer|Caissier|Cajero|Kassamedewerker|Cassiere
paid|Paid|Gegeben|Payé|Entregado|Betaald|Contanti
change|Change|Rückgeld|Rendu|Cambio|Wisselgeld|Resto
original_invoice|Original invoice|Ursprungsrechnung|Facture d'origine|Factura rectificada|Oorspronkelijke factuur|Fattura originale
reason|Reason|Grund|Motif|Motivo|Reden|Motivo
carrier|Carrier|Spediteur|Transporteur|Transportista|Vervoerder|Corriere
tracking|Tracking number|Sendungsnummer|N° de suivi|N.º de seguimiento|Trackingnummer|N. di tracciamento
ship_date|Shipped on|Versanddatum|Date d'expédition|Fecha de envío|Verzonden op|Data di spedizione
eta|Estimated delivery|Voraussichtliche Zustellung|Livraison prévue|Entrega estimada|Verwachte levering|Consegna prevista
window|Delivery window|Zeitfenster|Créneau de livraison|Franja de entrega|Tijdvak|Fascia oraria
weight|Weight|Gewicht|Poids|Peso|Gewicht|Peso
packages|Packages|Packstücke|Colis|Bultos|Colli|Colli
recipient|Recipient|Empfänger|Destinataire|Destinatario|Ontvanger|Destinatario
guest|Guest|Gast|Client|Huésped|Gast|Ospite
hotel|Hotel|Hotel|Hôtel|Hotel|Hotel|Hotel
confirmation|Confirmation number|Buchungsnummer|N° de confirmation|N.º de confirmación|Bevestigingsnummer|N. di conferma
check_in|Check-in|Anreise|Arrivée|Entrada|Aankomst|Arrivo
check_out|Check-out|Abreise|Départ|Salida|Vertrek|Partenza
room|Room type|Zimmerkategorie|Type de chambre|Tipo de habitación|Kamertype|Tipologia camera
rate|Rate per night|Preis pro Nacht|Prix par nuit|Precio por noche|Prijs per nacht|Prezzo per notte
guests|Guests|Personen|Personnes|Personas|Personen|Persone
passenger|Passenger|Passagier|Passager|Pasajero|Passagier|Passeggero
booking_ref|Booking reference|Buchungscode|Référence de réservation|Localizador|Boekingscode|Codice prenotazione
flight|Flight|Flug|Vol|Vuelo|Vlucht|Volo
departure|Departure|Abflug|Départ|Salida|Vertrek|Partenza
arrival|Arrival|Ankunft|Arrivée|Llegada|Aankomst|Arrivo
seat|Seat|Sitzplatz|Siège|Asiento|Stoel|Posto
baggage|Baggage|Gepäck|Bagages|Equipaje|Bagage|Bagaglio
fare|Fare|Flugpreis|Tarif|Tarifa|Ticketprijs|Tariffa
taxes_fees|Taxes and fees|Steuern und Gebühren|Taxes et frais|Tasas|Belastingen en toeslagen|Tasse e supplementi
employee|Employee|Mitarbeiter|Salarié|Empleado|Werknemer|Dipendente
employer|Employer|Arbeitgeber|Employeur|Empresa|Werkgever|Datore di lavoro
period|Pay period|Abrechnungszeitraum|Période|Periodo|Periode|Periodo di paga
from|From|Von|Du|Desde|Van|Dal
to|To|Bis|Au|Hasta|Tot|Al
pay_date|Pay date|Auszahlung am|Date de paiement|Fecha de pago|Uitbetaald op|Data di pagamento
gross|Gross pay|Bruttolohn|Salaire brut|Salario bruto|Brutoloon|Retribuzione lorda
income_tax|Income tax|Lohnsteuer|Impôt sur le revenu|IRPF|Loonheffing|IRPEF
social|Social security|Sozialversicherung|Cotisations sociales|Seguridad Social|Sociale premies|Contributi INPS
net|Net pay|Nettolohn|Net à payer|Líquido a percibir|Nettoloon|Netto in busta
hours|Hours|Stunden|Heures|Horas|Uren|Ore
hourly_rate|Hourly rate|Stundenlohn|Taux horaire|Precio hora|Uurloon|Paga oraria
account_holder|Account holder|Kontoinhaber|Titulaire|Titular|Rekeninghouder|Intestatario
statement|Account statement|Kontoauszug|Relevé de compte|Extracto de cuenta|Rekeningoverzicht|Estratto conto
opening|Opening balance|Anfangssaldo|Solde initial|Saldo inicial|Beginsaldo|Saldo iniziale
closing|Closing balance|Endsaldo|Solde final|Saldo final|Eindsaldo|Saldo finale
bank|Bank|Bank|Banque|Banco|Bank|Banca
provider|Provider|Versorger|Fournisseur|Comercializadora|Leverancier|Fornitore
meter_prev|Previous reading|Vorheriger Zählerstand|Ancien index|Lectura anterior|Vorige meterstand|Lettura precedente
meter_curr|Current reading|Aktueller Zählerstand|Nouvel index|Lectura actual|Huidige meterstand|Lettura attuale
tariff|Tariff|Tarif|Offre|Tarifa|Tarief|Offerta
billing_period|Billing period|Abrechnungszeitraum|Période de facturation|Periodo de facturación|Factuurperiode|Periodo di fatturazione
amount_due|Amount due|Zu zahlender Betrag|Montant à payer|Importe a pagar|Te betalen|Importo da pagare
event|Event|Veranstaltung|Événement|Evento|Evenement|Evento
venue|Venue|Ort|Lieu|Lugar|Locatie|Luogo
doors|Doors open|Einlass|Ouverture des portes|Apertura de puertas|Deuren open|Apertura porte
start|Start|Beginn|Début|Inicio|Aanvang|Inizio
end|End|Ende|Fin|Fin|Einde|Fine
section|Section|Block|Secteur|Sector|Vak|Settore
row|Row|Reihe|Rang|Fila|Rij|Fila
ticket_holder|Ticket holder|Karteninhaber|Titulaire du billet|Titular de la entrada|Tickethouder|Intestatario
price|Price|Preis|Prix|Precio|Prijs|Prezzo
booking_fee|Booking fee|Vorverkaufsgebühr|Frais de réservation|Gastos de gestión|Servicekosten|Diritti di prevendita
order_no|Order number|Bestellnummer|N° de commande|N.º de pedido|Bestelnummer|N. ordine
timesheet|Timesheet|Stundenzettel|Feuille de temps|Parte de horas|Urenstaat|Foglio ore
project|Project|Projekt|Projet|Proyecto|Project|Progetto
week_of|Week starting|Woche ab|Semaine du|Semana del|Week van|Settimana dal
day|Day|Tag|Jour|Día|Dag|Giorno
total_hours|Total hours|Gesamtstunden|Total heures|Total horas|Totaal uren|Totale ore
approved_by|Approved by|Genehmigt von|Approuvé par|Aprobado por|Goedgekeurd door|Approvato da
meeting|Meeting|Besprechung|Réunion|Reunión|Overleg|Riunione
location|Location|Ort|Lieu|Lugar|Locatie|Luogo
organizer|Organizer|Organisator|Organisateur|Organizador|Organisator|Organizzatore
attendees|Attendees|Teilnehmer|Participants|Asistentes|Deelnemers|Partecipanti
agenda|Agenda|Tagesordnung|Ordre du jour|Orden del día|Agenda|Ordine del giorno
"""
LABELS: dict[str, dict[str, str]] = {}
for _line in _LABEL_TABLE.strip().splitlines():
    _parts = _line.split("|")
    assert len(_parts) == 1 + len(LANGS), _line
    LABELS[_parts[0]] = dict(zip(LANGS, _parts[1:]))

GREETING = {"en": ("Dear {n},", "Hello {n},", "Hi {n},"), "de": ("Sehr geehrte Damen und Herren,", "Hallo {n},", "Guten Tag {n},"),
            "fr": ("Bonjour {n},", "Madame, Monsieur,"), "es": ("Estimado/a {n}:", "Hola {n},"),
            "nl": ("Beste {n},", "Geachte heer/mevrouw,"), "it": ("Gentile {n},", "Buongiorno {n},")}
CLOSING = {"en": ("Best regards,", "Kind regards,", "Thank you,"), "de": ("Mit freundlichen Grüßen", "Viele Grüße"),
           "fr": ("Cordialement,", "Bien à vous,"), "es": ("Un saludo,", "Atentamente,"),
           "nl": ("Met vriendelijke groet,", "Groeten,"), "it": ("Cordiali saluti,", "Distinti saluti,")}
INTRO = {"en": ("Please find the details of your document below.", "As discussed, here is a summary for your records.",
                "This message confirms the information listed below."),
         "de": ("anbei erhalten Sie die Einzelheiten zu Ihrem Vorgang.", "wie besprochen hier die Übersicht für Ihre Unterlagen."),
         "fr": ("Vous trouverez ci-dessous le détail de votre document.", "Comme convenu, voici le récapitulatif."),
         "es": ("A continuación encontrará los detalles de su documento.", "Tal y como acordamos, le enviamos el resumen."),
         "nl": ("Hieronder vindt u de gegevens van uw document.", "Zoals besproken stuur ik u hierbij het overzicht."),
         "it": ("Di seguito trova i dettagli del documento.", "Come concordato, le inviamo il riepilogo.")}
BOILER = {"en": ("All prices include applicable taxes unless stated otherwise.", "Please quote the document number on all correspondence.",
                 "Goods remain our property until paid in full.", "Questions? Our customer service team is happy to help.",
                 "Thank you for your business.", "Please check the details carefully and let us know of any discrepancy.",
                 "Late payments may be subject to interest as permitted by law.", "This document was generated electronically and is valid without a signature."),
           "de": ("Bitte geben Sie bei Zahlung die Belegnummer an.", "Die Ware bleibt bis zur vollständigen Bezahlung unser Eigentum.",
                  "Bei Fragen steht Ihnen unser Kundenservice gerne zur Verfügung.", "Vielen Dank für Ihren Auftrag.",
                  "Bitte prüfen Sie die Angaben und melden Sie Abweichungen umgehend.", "Dieser Beleg wurde maschinell erstellt und ist ohne Unterschrift gültig."),
           "fr": ("Merci de rappeler le numéro du document lors de votre règlement.", "Les marchandises restent notre propriété jusqu'au paiement intégral.",
                  "Notre service client reste à votre disposition.", "Merci de votre confiance.",
                  "Veuillez vérifier les informations et nous signaler toute erreur.", "Document établi électroniquement, valable sans signature."),
           "es": ("Indique el número de documento en el pago.", "La mercancía es propiedad del vendedor hasta su pago completo.",
                  "Nuestro servicio de atención al cliente está a su disposición.", "Gracias por su confianza.",
                  "Revise los datos y comuníquenos cualquier discrepancia.", "Documento generado electrónicamente, válido sin firma."),
           "nl": ("Vermeld bij betaling altijd het documentnummer.", "Goederen blijven ons eigendom tot volledige betaling.",
                  "Met vragen kunt u terecht bij onze klantenservice.", "Bedankt voor uw opdracht.",
                  "Controleer de gegevens en meld eventuele afwijkingen.", "Dit document is elektronisch aangemaakt en geldig zonder handtekening."),
           "it": ("Si prega di indicare il numero del documento nel pagamento.", "La merce resta di nostra proprietà fino al saldo.",
                  "Il nostro servizio clienti è a sua disposizione.", "Grazie per averci scelto.",
                  "Verifichi i dati e ci segnali eventuali discrepanze.", "Documento generato elettronicamente, valido senza firma.")}

NOTICE = {"en": ("We process your personal data only to fulfil this contract and to meet our legal obligations; you can find details in our privacy policy on our website.",
                  "If any of the information shown is incorrect, please contact us as soon as possible so that we can correct our records and, where necessary, issue an updated document.",
                  "Please keep this document for your records, as you may need it for warranty claims, expense reports or tax purposes."),
          "de": ("Wir verarbeiten Ihre personenbezogenen Daten ausschließlich zur Vertragserfüllung und aufgrund gesetzlicher Pflichten; Einzelheiten finden Sie in unserer Datenschutzerklärung.",
                 "Sollten Angaben in diesem Dokument nicht korrekt sein, wenden Sie sich bitte umgehend an uns, damit wir unsere Unterlagen berichtigen und gegebenenfalls ein neues Dokument ausstellen können.",
                 "Bitte bewahren Sie dieses Dokument für Ihre Unterlagen auf, da Sie es für Gewährleistungsansprüche, Spesenabrechnungen oder steuerliche Zwecke benötigen könnten."),
          "fr": ("Nous traitons vos données personnelles uniquement pour l'exécution du contrat et le respect de nos obligations légales ; les détails figurent dans notre politique de confidentialité.",
                 "Si une information de ce document est inexacte, veuillez nous contacter rapidement afin que nous puissions corriger nos fichiers et, le cas échéant, émettre un nouveau document.",
                 "Conservez ce document : il pourra vous être demandé pour une réclamation au titre de la garantie, une note de frais ou des besoins fiscaux."),
          "es": ("Tratamos sus datos personales únicamente para la ejecución del contrato y el cumplimiento de nuestras obligaciones legales; encontrará más información en nuestra política de privacidad.",
                 "Si alguno de los datos de este documento no es correcto, póngase en contacto con nosotros lo antes posible para que podamos corregirlo y, en su caso, emitir un documento nuevo.",
                 "Conserve este documento, ya que puede necesitarlo para reclamaciones de garantía, notas de gastos o fines fiscales."),
          "nl": ("Wij verwerken uw persoonsgegevens uitsluitend voor de uitvoering van de overeenkomst en om aan wettelijke verplichtingen te voldoen; meer informatie vindt u in onze privacyverklaring.",
                 "Klopt een van de gegevens in dit document niet, neem dan zo snel mogelijk contact met ons op zodat wij onze administratie kunnen corrigeren en zo nodig een nieuw document kunnen opstellen.",
                 "Bewaar dit document goed, want u heeft het mogelijk nodig voor garantieaanspraken, onkostendeclaraties of de belastingaangifte."),
          "it": ("Trattiamo i suoi dati personali esclusivamente per l'esecuzione del contratto e per adempiere agli obblighi di legge; i dettagli sono disponibili nella nostra informativa sulla privacy.",
                 "Se alcune informazioni riportate non fossero corrette, la preghiamo di contattarci al più presto affinché possiamo correggere i nostri archivi ed eventualmente emettere un nuovo documento.",
                 "Conservi questo documento, poiché potrebbe servirle per richieste in garanzia, note spese o adempimenti fiscali.")}

# --------------------------------------------------------------------------- word lists
FIRST = {"en": "James Olivia Ethan Grace Noah Chloe Liam Harper Owen Isla Mason Ruby Caleb Nora".split(),
         "de": "Lukas Anna Jonas Lea Felix Marie Tobias Laura Florian Katrin Moritz Sabine".split(),
         "fr": "Julien Camille Antoine Chloé Mathieu Léa Nicolas Manon Hugo Pauline Théo Claire".split(),
         "es": "Javier Lucía Pablo Carmen Diego Elena Sergio Marta Álvaro Paula Raúl Nerea".split(),
         "nl": "Daan Sanne Bram Lotte Joris Femke Thijs Anouk Ruben Eva Sem Iris".split(),
         "it": "Marco Giulia Luca Chiara Matteo Sara Davide Elisa Andrea Francesca Paolo Silvia".split()}
LAST = {"en": "Whitfield Carver Ashby Holloway Pembroke Lindqvist Marsh Talbot Quinlan Brennan Ellery Fairbanks".split(),
        "de": "Krämer Lindner Hoffmann Brandt Vogel Seidel Kessler Albrecht Winkler Hartmann Busch Roth".split(),
        "fr": "Moreau Lefèvre Garnier Rousseau Fontaine Chevalier Lambert Girard Mercier Dubois Faure Perrin".split(),
        "es": "Navarro Ortega Castillo Romero Delgado Molina Iglesias Herrera Vidal Cabrera Rubio Soler".split(),
        "nl": "de Vries Jansen Bakker Visser Smit Meijer Mulder Bos Vos Dekker Kuiper Brouwer".split(),
        "it": "Rossi Ferraro Conti Galli Marchetti Barbieri Rinaldi Lombardi Moretti Fontana Greco Testa".split()}
# Dutch "de Vries" got split above; join two-word surnames back
LAST["nl"] = ["de Vries" if w == "de" else w for w in LAST["nl"] if w != "Vries"]
CO_WORDS = "Northgate Bluewater Alder Kestrel Ironbridge Silverline Harbor Meridian Larkspur Copperfield Redwood Summit Brightway Oakmont Fernhill Stonebrook".split()
CO_KIND = {"en": ("Supplies", "Logistics", "Systems", "Trading", "Works", "Solutions", "Foods"),
           "de": ("Handel", "Technik", "Logistik", "Bürobedarf", "Maschinenbau"), "fr": ("Distribution", "Services", "Équipements", "Négoce"),
           "es": ("Suministros", "Distribuciones", "Servicios", "Comercial"), "nl": ("Groothandel", "Techniek", "Logistiek", "Services"),
           "it": ("Forniture", "Servizi", "Distribuzione", "Impianti")}
CITIES = {"en-US": "Springfield Riverton Fairview Madison Georgetown Clinton Ashland Salem".split(),
          "en-GB": "Ashford Bramley Kingsbridge Whitby Thornbury Marlow Hexham Ludlow".split(),
          "de-DE": "Bielefeld Kassel Würzburg Ulm Rostock Freiburg Paderborn Lübeck".split(),
          "de-CH": "Winterthur Luzern Aarau Thun Chur Baden Zug Olten".split(),
          "fr-FR": "Rennes Tours Angers Dijon Nîmes Limoges Annecy Poitiers".split(),
          "es-ES": "Zaragoza Murcia Valladolid Córdoba Alicante Gijón Burgos Salamanca".split(),
          "nl-NL": "Utrecht Zwolle Haarlem Arnhem Leiden Breda Delft Groningen".split(),
          "it-IT": "Bergamo Verona Padova Parma Modena Brescia Pisa Trento".split()}
STREETS = {"en": ("Oak Avenue", "Mill Road", "Station Street", "Elm Drive", "Church Lane", "Harbour Way"),
           "de": ("Hauptstraße", "Bahnhofstraße", "Lindenweg", "Gartenstraße", "Industriestraße"),
           "fr": ("rue des Lilas", "avenue Victor Hugo", "rue du Moulin", "boulevard Pasteur"),
           "es": ("Calle Mayor", "Avenida de la Paz", "Calle del Sol", "Paseo de Gracia"),
           "nl": ("Kerkstraat", "Dorpsweg", "Stationsplein", "Molenlaan"), "it": ("Via Roma", "Via Garibaldi", "Corso Italia", "Via dei Mille")}
PRODUCTS = {"en": ("Office chair, ergonomic", "Printer paper A4, 500 sheets", "Toner cartridge black", "USB-C docking station", "Desk lamp LED",
                   "Wireless keyboard", "Monitor arm, dual", "Shipping boxes, large", "Coffee beans 1 kg", "Safety gloves, size L",
                   "Cable ties 200 pcs", "Whiteboard markers set", "Laptop sleeve 14 inch", "Consulting services", "On-site installation",
                   "Annual software license", "Cleaning service", "Network switch 24-port", "Label printer", "Filing cabinet, 3 drawers"),
            "de": ("Bürostuhl ergonomisch", "Kopierpapier A4", "Tonerkartusche schwarz", "Dockingstation USB-C", "Schreibtischleuchte LED",
                   "Funktastatur", "Monitorhalterung", "Versandkartons groß", "Kaffeebohnen 1 kg", "Arbeitshandschuhe Gr. L",
                   "Kabelbinder 200 Stk.", "Montage vor Ort", "Softwarelizenz jährlich", "Beratungsleistung", "Aktenschrank"),
            "fr": ("Chaise de bureau ergonomique", "Ramette papier A4", "Cartouche de toner noir", "Station d'accueil USB-C", "Lampe de bureau LED",
                   "Clavier sans fil", "Bras pour écran", "Cartons d'expédition", "Café en grains 1 kg", "Gants de protection",
                   "Installation sur site", "Licence logicielle annuelle", "Prestation de conseil", "Armoire de classement"),
            "es": ("Silla de oficina ergonómica", "Papel A4 500 hojas", "Cartucho de tóner negro", "Base de conexión USB-C", "Lámpara de escritorio LED",
                   "Teclado inalámbrico", "Soporte para monitor", "Cajas de envío grandes", "Café en grano 1 kg", "Guantes de seguridad",
                   "Instalación in situ", "Licencia de software anual", "Servicios de consultoría", "Archivador metálico"),
            "nl": ("Bureaustoel ergonomisch", "Printpapier A4", "Tonercartridge zwart", "USB-C dockingstation", "Bureaulamp LED",
                   "Draadloos toetsenbord", "Monitorarm", "Verzenddozen groot", "Koffiebonen 1 kg", "Werkhandschoenen",
                   "Installatie op locatie", "Jaarlicentie software", "Advieswerkzaamheden", "Archiefkast"),
            "it": ("Sedia da ufficio ergonomica", "Carta A4 risma", "Cartuccia toner nero", "Docking station USB-C", "Lampada da scrivania LED",
                   "Tastiera wireless", "Braccio per monitor", "Scatole da spedizione", "Caffè in grani 1 kg", "Guanti da lavoro",
                   "Installazione in loco", "Licenza software annuale", "Consulenza", "Cassettiera")}
PAY_METHODS = {"en": ("Bank transfer", "Credit card", "Direct debit", "PayPal", "Cash"), "de": ("Überweisung", "Lastschrift", "Kreditkarte", "Bar"),
               "fr": ("Virement bancaire", "Carte bancaire", "Prélèvement", "Espèces"), "es": ("Transferencia bancaria", "Tarjeta", "Domiciliación", "Efectivo"),
               "nl": ("Overboeking", "iDEAL", "Automatische incasso", "Contant"), "it": ("Bonifico bancario", "Carta di credito", "RID", "Contanti")}


# --------------------------------------------------------------------------- locales
@dataclass(frozen=True)
class Locale:
    code: str
    lang: str
    currency: str
    symbol: str
    symbol_before: bool
    dec: str
    grp: str
    date_styles: tuple[str, ...]  # see fmt_date
    ampm: bool


LOCALES = {
    "en-US": Locale("en-US", "en", "USD", "$", True, ".", ",", ("mdy_long", "mdy_short", "mdy_num", "iso"), True),
    "en-GB": Locale("en-GB", "en", "GBP", "£", True, ".", ",", ("dmy_long", "dmy_short", "dmy_slash", "iso"), False),
    "de-DE": Locale("de-DE", "de", "EUR", "€", False, ",", ".", ("dmy_dot", "dmy_dot", "iso"), False),
    "de-CH": Locale("de-CH", "de", "CHF", "CHF", True, ".", "'", ("dmy_dot", "iso"), False),
    "fr-FR": Locale("fr-FR", "fr", "EUR", "€", False, ",", "", ("dmy_slash", "dmy_slash", "iso"), False),
    "es-ES": Locale("es-ES", "es", "EUR", "€", False, ",", ".", ("dmy_slash", "dmy_slash", "iso"), False),
    "nl-NL": Locale("nl-NL", "nl", "EUR", "€", True, ",", ".", ("dmy_dot", "dmy_slash", "iso"), False),
    "it-IT": Locale("it-IT", "it", "EUR", "€", False, ",", ".", ("dmy_slash", "dmy_dot", "iso"), False),
}
TAX_RATES = {"en-US": (0, 6, 7, 8), "en-GB": (20,), "de-DE": (19, 7), "de-CH": (8.1,), "fr-FR": (20, 10), "es-ES": (21, 10),
             "nl-NL": (21, 9), "it-IT": (22, 10)}
MONTH_NAMES = "January February March April May June July August September October November December".split()


class Ctx:
    """One document's random source, locale and formatting choices."""

    def __init__(self, rng: random.Random, loc: Locale):
        self.rng, self.loc = rng, loc
        self.date_style = rng.choice(loc.date_styles)
        self.money_code = rng.random() < 0.25           # "EUR 12,50" instead of "12,50 €"
        self.uhr = loc.lang == "de" and rng.random() < 0.4

    def L(self, key: str) -> str:
        return LABELS[key][self.loc.lang]

    def num(self, x: float, decimals: int) -> str:
        s = f"{abs(x):,.{decimals}f}".replace(",", "\0").replace(".", self.loc.dec).replace("\0", self.loc.grp)
        return ("-" if x < 0 else "") + s

    def money(self, cents: int) -> str:
        assert isinstance(cents, int) and cents >= 0
        s = self.num(cents / 100, 2)
        if self.money_code:
            return f"{self.loc.currency} {s}"
        sym = self.loc.symbol
        if self.loc.symbol_before:
            return f"{sym} {s}" if len(sym) > 1 or self.loc.code == "nl-NL" else f"{sym}{s}"
        return f"{s} {sym}"

    def date(self, d: dt.date, style: str | None = None) -> str:
        style = style or self.date_style
        if style == "mdy_num" and d.day <= 12:           # keep US numeric dates unambiguous
            style = "mdy_long"
        return fmt_date(d, style)

    def time(self, t: dt.time) -> str:
        if self.loc.ampm:
            h = t.hour % 12 or 12
            return f"{h}:{t.minute:02d} {'AM' if t.hour < 12 else 'PM'}"
        return f"{t.hour:02d}:{t.minute:02d}" + (" Uhr" if self.uhr else "")

    def datetime(self, d: dt.date, t: dt.time) -> str:
        sep = self.rng.choice((" ", ", ", " at ") if self.loc.lang == "en" else (" ", ", "))
        return self.date(d) + sep + self.time(t)


def fmt_date(d: dt.date, style: str) -> str:
    m = MONTH_NAMES[d.month - 1]
    return {"mdy_long": f"{m} {d.day}, {d.year}", "mdy_short": f"{m[:3]} {d.day}, {d.year}",
            "mdy_num": f"{d.month:02d}/{d.day:02d}/{d.year}", "dmy_long": f"{d.day} {m} {d.year}",
            "dmy_short": f"{d.day} {m[:3]} {d.year}", "dmy_slash": f"{d.day:02d}/{d.month:02d}/{d.year}",
            "dmy_dot": f"{d.day:02d}.{d.month:02d}.{d.year}", "iso": d.isoformat()}[style]


# --------------------------------------------------------------------------- fields and blocks
TYPE_TARGET = {"text": 0.35, "number": 0.25, "date": 0.12, "time": 0.04, "datetime": 0.06, "duration": 0.08, "list": 0.10}
# sampling weights: the target shares, raised for types that fewer documents can offer (tuned on 2,000 docs)
TYPE_WEIGHT = {"text": 0.26, "number": 0.22, "date": 0.12, "time": 0.045, "datetime": 0.17, "duration": 0.13, "list": 0.15}
SPEC_KEYS = {"type", "items", "unit", "decimals", "integer", "instructions"}


@dataclass
class Field:
    name: str
    type: str
    value: object                 # None = the document does not state it
    instructions: tuple[str, ...]
    spec: dict = field(default_factory=dict)


@dataclass
class Doc:
    kind: str
    title: str
    blocks: list = field(default_factory=list)    # ("kv", [(label, value)]) | ("table", headers, rows) | ("para", text)
    fields: list[Field] = field(default_factory=list)
    reference_date: dt.date | None = None
    sender: str = ""
    recipient: str = ""

    def add(self, name, type_, value, instructions, **spec):
        self.fields.append(Field(name, type_, value, tuple(instructions), spec))


def iso_t(t: dt.time) -> str:
    return f"{t.hour:02d}:{t.minute:02d}"


def money_field(doc: Doc, ctx: Ctx, name: str, cents: int | None, instructions):
    doc.add(name, "number", None if cents is None else round(cents / 100, 2), instructions, decimals=2, unit=ctx.loc.currency)


def person(ctx: Ctx) -> str:
    lang = ctx.loc.lang
    return f"{ctx.rng.choice(FIRST[lang])} {ctx.rng.choice(LAST[lang])}"


def company(ctx: Ctx) -> str:
    lang, r = ctx.loc.lang, ctx.rng
    suffix = {"en-US": ("Inc.", "LLC", "Corp."), "en-GB": ("Ltd", "Ltd.", "plc"), "de-DE": ("GmbH", "AG", "GmbH & Co. KG"),
              "de-CH": ("AG", "GmbH"), "fr-FR": ("SARL", "SAS"), "es-ES": ("S.L.", "S.A."), "nl-NL": ("B.V.", "N.V."),
              "it-IT": ("S.r.l.", "S.p.A.")}[ctx.loc.code]
    base = r.choice(CO_WORDS) if r.random() < 0.6 else r.choice(LAST[lang])
    return f"{base} {r.choice(CO_KIND[lang])} {r.choice(suffix)}"


def address(ctx: Ctx) -> tuple[str, str]:
    r, lang = ctx.rng, ctx.loc.lang
    city, no, street = r.choice(CITIES[ctx.loc.code]), r.randint(1, 240), r.choice(STREETS[lang])
    line = f"{no} {street}" if lang in ("en", "fr") else f"{street} {no}"
    zip_ = {"en-US": f"{r.randint(10000, 99999)}", "en-GB": f"{r.choice('ABCDEHKLMN')}{r.choice('ABCDEHKLMN')}{r.randint(1, 19)} {r.randint(1, 9)}{r.choice('ABDEFGHJLNPQRSTUWXYZ')}{r.choice('ABDEFGHJLNPQRSTUWXYZ')}",
            "nl-NL": f"{r.randint(1000, 9999)} {r.choice('ABCDEFGHJKLMNPRSTVWXZ')}{r.choice('ABCDEFGHJKLMNPRSTVWXZ')}",
            "de-CH": f"{r.randint(1000, 9999)}"}
    zip_ = zip_[ctx.loc.code] if ctx.loc.code in zip_ else f"{r.randint(10000, 99999)}"
    city_line = f"{city}, {zip_}" if ctx.loc.code == "en-US" else (f"{city} {zip_}" if ctx.loc.code == "en-GB" else f"{zip_} {city}")
    return f"{line}, {city_line}", city


def email_of(name: str, domain_from: str) -> str:
    local = re.sub(r"[^a-z]", "", name.split()[0].lower().translate(str.maketrans("éèáíóúàüöäñç", "eeaiouauoanc")))
    dom = re.sub(r"[^a-z]", "", domain_from.split()[0].lower().translate(str.maketrans("éèáíóúàüöäñç", "eeaiouauoanc")))
    return f"{local}@{dom}.example"


def rand_date(r: random.Random) -> dt.date:
    return dt.date(2024, 1, 1) + dt.timedelta(days=r.randint(0, 365 * 3))


def rand_time(r: random.Random, lo: int = 7, hi: int = 20, step: int = 5) -> dt.time:
    return dt.time(r.randint(lo, hi), r.randrange(0, 60, step))


def doc_no(r: random.Random, prefix: str) -> str:
    return f"{prefix}-{r.randint(2024, 2027)}-{r.randint(100, 99999):05d}" if r.random() < 0.6 else f"{prefix}{r.randint(10000, 9999999)}"


def iban(r: random.Random, loc: Locale) -> str:
    cc = loc.code[-2:] if loc.code != "en-US" else "GB"
    digits = "".join(str(r.randint(0, 9)) for _ in range(18))
    return f"{cc}{r.randint(10, 99)} " + " ".join(digits[i:i + 4] for i in range(0, 18, 4))


FOOTER_LABELS = {"en": ("Phone", "Email", "Web", "Company reg. no.", "Office hours"), "de": ("Telefon", "E-Mail", "Web", "Handelsregister", "Geschäftszeiten"),
                 "fr": ("Téléphone", "E-mail", "Site", "RCS", "Horaires"), "es": ("Teléfono", "Correo", "Web", "Registro Mercantil", "Horario"),
                 "nl": ("Telefoon", "E-mail", "Website", "KvK-nummer", "Openingstijden"), "it": ("Telefono", "Email", "Sito", "REA", "Orari")}
WEEKDAY_SPAN = {"en": "Mon–Fri", "de": "Mo–Fr", "fr": "lun.–ven.", "es": "lun.–vie.", "nl": "ma–vr", "it": "lun–ven"}


def filler(doc: Doc, ctx: Ctx, k: int):
    """Boilerplate and a contact footer: realistic length and distractors, never a gold value."""
    r, lang = ctx.rng, ctx.loc.lang
    k = min(len(BOILER[lang]), k + r.randint(2, 5))
    sents = r.sample(BOILER[lang], k)
    cut = r.randint(1, k)
    doc.blocks.append(("para", " ".join(sents[:cut])))
    if cut < k:
        doc.blocks.append(("para", " ".join(sents[cut:])))
    if r.random() < 0.8:
        doc.blocks.append(("para", " ".join(r.sample(NOTICE[lang], r.randint(1, 3)))))
    if r.random() < 0.85:
        lab = FOOTER_LABELS[lang]
        name = doc.sender or company(ctx)
        dom = email_of("info x", name).split("@")[1]
        doc.blocks.append(("kv", [(lab[0], f"+{r.randint(1, 49)} {r.randint(10, 999)} {r.randint(100000, 9999999)}"), (lab[1], f"info@{dom}"),
                                  (lab[2], f"www.{dom.replace('.example', '')}.example"), (lab[3], f"{r.choice('ABHR')}{r.choice('ABHR')} {r.randint(10000, 999999)}"),
                                  (lab[4], f"{WEEKDAY_SPAN[lang]} 08:00–18:00" if lang != "en" or ctx.loc.code == "en-GB" else f"{WEEKDAY_SPAN[lang]} 8:00 AM–6:00 PM")]))


# --------------------------------------------------------------------------- commercial documents (shared builder)
COMMERCIAL = {"invoice": "INV", "purchase_order": "PO", "quote": "Q", "credit_note": "CN", "delivery_note": "DN", "receipt": "R"}


def build_commercial(ctx: Ctx, kind: str) -> Doc:
    r, L = ctx.rng, ctx.L
    doc = Doc(kind, L(kind))
    seller, buyer = company(ctx), (company(ctx) if kind != "receipt" else person(ctx))
    s_addr, s_city = address(ctx)
    b_addr, b_city = address(ctx)
    doc.sender, doc.recipient = seller, buyer
    number = doc_no(r, COMMERCIAL[kind] if ctx.loc.lang == "en" else r.choice(("", COMMERCIAL[kind])) or "")
    number = number.lstrip("-")
    issue = rand_date(r)
    n_items = r.randint(2, 10) if kind != "receipt" else r.randint(2, 12)
    names = r.sample(PRODUCTS[ctx.loc.lang], min(n_items, len(PRODUCTS[ctx.loc.lang])))
    rows, amounts, qtys = [], [], []
    for nm in names:
        q = r.choice((1, 1, 2, 3, 4, 5, 6, 10, 12, 20, 25))
        unit = r.choice((r.randint(99, 9999), r.randint(1000, 60000), r.randint(150, 3000)))
        amt = q * unit
        qtys.append(q)
        amounts.append(amt)
        rows.append([nm, str(q), ctx.money(unit), ctx.money(amt)] if kind != "delivery_note" else [nm, str(q)])
    subtotal = sum(amounts)
    discount = r.choice((0, 0, 0, round(subtotal * r.choice((0.03, 0.05, 0.1)))))
    shipping = r.choice((0, 0, r.randint(490, 2990)))
    rate = r.choice(TAX_RATES[ctx.loc.code])
    tax = round((subtotal - discount + shipping) * rate / 100)
    total = subtotal - discount + shipping + tax
    priced = kind != "delivery_note"

    head = [(L("number") if r.random() < 0.5 else f"{L(kind)} {L('number')}", number), (L("date"), ctx.date(issue))]
    order_ref = doc_no(r, "PO") if r.random() < 0.5 and kind in ("invoice", "delivery_note", "credit_note") else None
    if order_ref:
        head.append((L("order_ref"), order_ref))
    due = issue + dt.timedelta(days=r.choice((7, 10, 14, 30, 45, 60))) if kind == "invoice" and r.random() < 0.75 else None
    if due:
        head.append((L("due_date"), ctx.date(due)))
    valid = issue + dt.timedelta(days=r.choice((14, 30, 60, 90))) if kind == "quote" else None
    if valid:
        head.append((L("valid_until"), ctx.date(valid)))
    deliv = issue + dt.timedelta(days=r.randint(1, 21)) if kind in ("purchase_order", "delivery_note", "quote") and r.random() < 0.8 else None
    if deliv:
        head.append((L("delivery_date"), ctx.date(deliv)))
    placed_t = rand_time(r, 6, 22, 1) if kind in ("invoice", "purchase_order", "receipt") and r.random() < 0.55 else None
    placed_d = issue - dt.timedelta(days=0 if kind == "receipt" else r.randint(0, 5))
    if placed_t:
        head.append((L("order_time") if kind != "receipt" else L("date"), ctx.datetime(placed_d, placed_t)))
        if kind == "receipt":
            head = [h for h in head if h[0] != L("date") or h[1] != ctx.date(issue)]
    vat_id = f"{ctx.loc.code[-2:]}{r.randint(100000000, 999999999)}" if r.random() < 0.6 and ctx.loc.code != "en-US" else None
    contact = person(ctx) if r.random() < 0.5 and kind != "receipt" else None
    cust_no = f"{r.randint(10000, 999999)}" if r.random() < 0.5 and kind != "receipt" else None
    if cust_no:
        head.append((L("customer_no"), cust_no))
    pay = r.choice(PAY_METHODS[ctx.loc.lang]) if priced and kind != "purchase_order" and r.random() < 0.6 else None
    acct = iban(r, ctx.loc) if kind == "invoice" and r.random() < 0.6 else None

    doc.blocks.append(("kv", [(L("supplier"), seller), ("", s_addr)] + ([(LABELS["vat_id"][ctx.loc.lang], vat_id)] if vat_id else [])))
    if kind != "receipt":
        doc.blocks.append(("kv", [(L("customer"), buyer), ("", b_addr)] + ([(L("contact"), contact)] if contact else [])))
    doc.blocks.append(("kv", head))
    headers = [L("description"), L("qty"), L("unit_price"), L("amount")] if priced else [L("description"), L("qty")]
    doc.blocks.append(("table", headers, rows))
    show_total = r.random() < 0.8 or (discount and shipping)  # a hidden total must stay a sum of <= 3 written amounts
    if priced:
        tot = [(L("subtotal"), ctx.money(subtotal))]
        if discount:
            tot.append((L("discount"), ctx.money(discount)))
        if shipping:
            tot.append((L("shipping"), ctx.money(shipping)))
        tot.append((f"{'Sales tax' if ctx.loc.code == 'en-US' else L('tax')} {ctx.num(rate, 1 if rate != int(rate) else 0)}%", ctx.money(tax)))
        if show_total:
            tot.append((L("total"), ctx.money(total)))
        if kind == "receipt" and pay and pay in ("Cash", "Bar", "Espèces", "Efectivo", "Contant", "Contanti"):
            given = (total // 1000 + 1) * 1000
            tot += [(L("paid"), ctx.money(given)), (L("change"), ctx.money(given - total))]
        if pay:
            tot.append((L("payment_method"), pay))
        if acct:
            tot.append(("IBAN", acct))
        doc.blocks.append(("kv", tot))
    terms_days = (due - issue).days if due else None
    terms_written = bool(due) and ctx.loc.lang == "en" and r.random() < 0.6
    if terms_written:
        doc.blocks.append(("para", f"{L('payment_terms')}: payable within {terms_days} days of the invoice date."))
    reason = None
    if kind == "credit_note":
        reason = r.choice({"en": ("Damaged goods returned", "Price correction", "Duplicate billing"),
                           "de": ("Rücksendung beschädigter Ware", "Preiskorrektur"), "fr": ("Retour de marchandise endommagée", "Correction de prix"),
                           "es": ("Devolución de mercancía dañada", "Corrección de precio"), "nl": ("Retour beschadigde goederen", "Prijscorrectie"),
                           "it": ("Reso merce danneggiata", "Rettifica prezzo")}[ctx.loc.lang])
        orig = doc_no(r, "INV")
        doc.blocks.insert(3, ("kv", [(L("original_invoice"), orig), (L("reason"), reason)]))
        doc.add("original_invoice_number", "text", orig, ("Number of the invoice this credit note refers to", "Original invoice number"))
        doc.add("credit_reason", "text", reason, ("Reason given for the credit", "Why the credit was issued"))
    filler(doc, ctx, r.randint(1, 4))

    # fields
    doc.add("document_number", "text", number, (f"The {kind.replace('_', ' ')} number", "Document number as printed", "Identifier of this document"))
    doc.add("supplier_name", "text", seller, ("Name of the issuing company", "Seller or supplier name", "Who issued the document"))
    if kind != "receipt":
        doc.add("customer_name", "text", buyer, ("Name of the customer", "Buyer or recipient company", "Who the document is addressed to"))
        doc.add("contact_person", "text", contact, ("Contact person at the customer", "Named contact on the customer side; null if none"))
        doc.add("customer_number", "text", cust_no, ("Customer number", "Customer account number; null if not given"))
    doc.add("supplier_city", "text", s_city, ("City of the supplier's address", "Town where the seller is located"))
    doc.add("vat_id", "text", vat_id if ctx.loc.code != "en-US" else None, ("Seller's VAT identification number", "Tax ID of the supplier; null if absent"))
    doc.add("issue_date", "date", issue.isoformat() if not (kind == "receipt" and placed_t) else placed_d.isoformat(),
            ("Date the document was issued", "Document date", "Issue date"))
    doc.add("item_descriptions", "list", names, ("Description of each line item, in order", "Names of the products or services listed", "All item names"), items="text")
    doc.add("line_item_count", "number", len(names), ("How many line items the document lists", "Number of item lines", "Count of positions"), integer=True)
    doc.add("total_quantity" if len(qtys) <= 3 else "first_item_quantity", "number", sum(qtys) if len(qtys) <= 3 else qtys[0],
            ("Total number of units ordered" if len(qtys) <= 3 else "Quantity of the first line item", "Units, as a number"), integer=True)
    if kind in ("invoice", "delivery_note", "credit_note"):
        doc.add("order_reference", "text", order_ref, ("Customer's purchase order number referenced", "PO number; null if none is quoted"))
    if priced:
        money_field(doc, ctx, "subtotal", subtotal, ("Net amount before tax", "Subtotal of all items", "Sum before VAT"))
        money_field(doc, ctx, "tax_amount", tax, ("Tax amount", "VAT or sales tax charged", "Amount of tax"))
        money_field(doc, ctx, "total_amount", total, ("Total amount due including tax", "Grand total", "Final amount to pay"))
        money_field(doc, ctx, "discount", discount or None, ("Discount granted, as a positive amount; null if none", "Discount amount"))
        money_field(doc, ctx, "shipping_cost", shipping or None, ("Shipping or delivery charge; null if none", "Freight cost"))
        doc.add("tax_rate", "number", rate, ("Tax rate in percent", "VAT percentage applied"), decimals=1, unit="percent")
        doc.add("line_amounts", "list", [round(a / 100, 2) for a in amounts], ("Line total of each item, in order", "Amount per line item"),
                items="number", decimals=2)
        doc.add("payment_method", "text", pay, ("How the document is paid", "Payment method; null if not stated"))
    if kind == "invoice":
        doc.add("due_date", "date", due.isoformat() if due else None, ("Payment due date", "Date by which payment is due; null if none"))
        doc.add("payment_terms", "duration", terms_days, ("Payment term in days (due date minus issue date if not written)", "Days allowed for payment"), unit="days")
        doc.add("iban", "text", acct, ("Bank account (IBAN) for payment", "IBAN to pay into; null if none"))
    if kind == "quote":
        doc.add("valid_until", "date", valid.isoformat(), ("Date until which the quote is valid", "Offer expiry date"))
        doc.add("validity_period", "duration", (valid - issue).days, ("How long the quote is valid, in days from its date", "Validity period"), unit="days")
    if kind in ("purchase_order", "delivery_note", "quote"):
        doc.add("delivery_date", "date", deliv.isoformat() if deliv else None, ("Requested or planned delivery date", "Delivery date; null if none"))
    if kind in ("invoice", "purchase_order", "receipt"):
        doc.add("order_datetime", "datetime", f"{placed_d.isoformat()}T{iso_t(placed_t)}" if placed_t else None,
                ("When the order was placed (date and time)", "Purchase date and time; null if no time is given"))
        doc.add("order_time", "time", iso_t(placed_t) if placed_t else None, ("Time of day of the purchase or order", "Time printed on the document"))
    return doc


# --------------------------------------------------------------------------- other kinds
def build_hotel(ctx: Ctx) -> Doc:
    r, L = ctx.rng, ctx.L
    doc = Doc("hotel_booking", f"{L('hotel')} – {L('confirmation')}")
    guest, hotel = person(ctx), f"{r.choice(('Hotel', 'Grand Hotel', 'Park Hotel', 'Hotel'))} {r.choice(CO_WORDS)}"
    addr, city = address(ctx)
    doc.sender, doc.recipient = hotel, guest
    conf = f"{r.choice('ABCDEFGHJKLMNPRSTUVWXYZ')}{r.randint(100000, 9999999)}"
    cin = rand_date(r)
    nights = r.randint(1, 9)
    cout = cin + dt.timedelta(days=nights)
    tin, tout = dt.time(r.choice((14, 15, 16)), r.choice((0, 0, 30))), dt.time(r.choice((10, 11, 12)), 0)
    room = r.choice(("Double room, city view", "Superior King", "Twin room", "Junior Suite", "Single room", "Deluxe Double"))
    guests = r.randint(1, 4)
    rate = r.randint(6900, 34900)
    city_tax = r.choice((0, r.randint(150, 450) * nights))
    total = rate * nights + city_tax
    breakfast = r.random() < 0.5
    kv = [(L("confirmation"), conf), (L("guest"), guest), (L("hotel"), hotel), ("", addr),
          (L("check_in"), ctx.datetime(cin, tin) if r.random() < 0.5 else ctx.date(cin)), (L("check_out"), ctx.date(cout)),
          (L("room"), room), (L("guests"), str(guests)), (L("rate"), ctx.money(rate))]
    written_tin = kv[4][1] != ctx.date(cin)
    if city_tax:
        kv.append(("City tax" if ctx.loc.lang == "en" else "Taxe de séjour" if ctx.loc.lang == "fr" else "Kurtaxe" if ctx.loc.lang == "de" else "Tasa turística" if ctx.loc.lang == "es" else "Toeristenbelasting" if ctx.loc.lang == "nl" else "Tassa di soggiorno", ctx.money(city_tax)))
    kv.append((L("total"), ctx.money(total)))
    doc.blocks.append(("kv", kv))
    if not written_tin:
        doc.blocks.append(("para", f"{L('check_in')}: {ctx.time(tin)} – 23:00. {L('check_out')}: {ctx.time(tout)}." if r.random() < 0.6
                           else f"{L('check_out')}: {ctx.time(tout)}."))
    else:
        doc.blocks.append(("para", f"{L('check_out')}: {ctx.time(tout)}."))
    tout_written = True
    tin_written = written_tin or (L('check_in') + ": " + ctx.time(tin)) in doc.blocks[-1][1]
    if ctx.loc.lang == "en" and r.random() < 0.5:
        doc.blocks.append(("para", f"Your stay: {nights} night{'s' if nights > 1 else ''}. " + ("Breakfast is included in your rate." if breakfast else "Breakfast is available for a surcharge.")))
    filler(doc, ctx, r.randint(2, 4))
    doc.add("guest_name", "text", guest, ("Name of the guest", "Who the reservation is for"))
    doc.add("hotel_name", "text", hotel, ("Name of the hotel", "Property name"))
    doc.add("hotel_city", "text", city, ("City where the hotel is", "Hotel location (city)"))
    doc.add("confirmation_number", "text", conf, ("Booking confirmation number", "Reservation code"))
    doc.add("room_type", "text", room, ("Room category booked", "Type of room"))
    doc.add("check_in_date", "date", cin.isoformat(), ("Arrival date", "Check-in date"))
    doc.add("check_out_date", "date", cout.isoformat(), ("Departure date", "Check-out date"))
    doc.add("nights", "duration", nights, ("Length of stay in days (nights)", "Number of nights, check-out minus check-in"), unit="days")
    doc.add("check_in_time", "time", iso_t(tin) if tin_written else None, ("Earliest check-in time", "Check-in time; null if not given"))
    doc.add("check_out_time", "time", iso_t(tout) if tout_written else None, ("Latest check-out time", "Check-out time"))
    doc.add("check_in_datetime", "datetime", f"{cin.isoformat()}T{iso_t(tin)}" if written_tin else None,
            ("Check-in date and time as one value; null unless both are given together", "Arrival date and time"))
    doc.add("guest_count", "number", guests, ("Number of guests", "How many people the booking is for"), integer=True)
    money_field(doc, ctx, "rate_per_night", rate, ("Room rate per night", "Nightly price"))
    money_field(doc, ctx, "city_tax", city_tax or None, ("City or tourist tax; null if none", "Local tax charged"))
    money_field(doc, ctx, "total_price", total, ("Total price of the stay", "Total amount"))
    return doc


AIRPORTS = (("Amsterdam", "AMS"), ("Frankfurt", "FRA"), ("Madrid", "MAD"), ("Lyon", "LYS"), ("Milan", "MXP"), ("Manchester", "MAN"),
            ("Denver", "DEN"), ("Boston", "BOS"), ("Zurich", "ZRH"), ("Barcelona", "BCN"), ("Hamburg", "HAM"), ("Rome", "FCO"))


def build_flight(ctx: Ctx) -> Doc:
    r, L = ctx.rng, ctx.L
    doc = Doc("flight_booking", f"{L('flight')} – {L('booking_ref')}")
    pax = person(ctx)
    airline = r.choice(("Skyrail Air", "Northwind Airways", "Aerolinea Sol", "Lumen Air", "Bluecrest"))
    doc.sender, doc.recipient = airline, pax
    ref = "".join(r.choice("ABCDEFGHJKLMNPQRSTUVWXYZ23456789") for _ in range(6))
    (c1, a1), (c2, a2) = r.sample(AIRPORTS, 2)
    fno = f"{r.choice(('SR', 'NW', 'AS', 'LM', 'BC'))} {r.randint(100, 9999)}"
    dd = rand_date(r)
    dep = dt.datetime.combine(dd, rand_time(r, 5, 21))
    mins = r.randint(45, 300)
    arr = dep + dt.timedelta(minutes=mins)
    seat = f"{r.randint(1, 38)}{r.choice('ABCDEF')}"
    bag = r.choice(("1 x 23 kg", "Hand luggage only", "2 x 23 kg", "1 x 20 kg"))
    fare, taxes = r.randint(3900, 49900), r.randint(1500, 9000)
    show_total = r.random() < 0.6
    dur_written = r.random() < 0.5
    kv = [(L("booking_ref"), ref), (L("passenger"), pax), (L("flight"), fno),
          (L("departure"), f"{c1} ({a1}) {ctx.datetime(dep.date(), dep.time())}"),
          (L("arrival"), f"{c2} ({a2}) {ctx.datetime(arr.date(), arr.time())}")]
    if dur_written:
        kv.append(("Duration" if ctx.loc.lang == "en" else "Dauer" if ctx.loc.lang == "de" else "Durée" if ctx.loc.lang == "fr" else "Duración" if ctx.loc.lang == "es" else "Duur" if ctx.loc.lang == "nl" else "Durata",
                   f"{mins // 60}h {mins % 60:02d}m"))
    kv += [(L("seat"), seat), (L("baggage"), bag), (L("fare"), ctx.money(fare)), (L("taxes_fees"), ctx.money(taxes))]
    if show_total:
        kv.append((L("total"), ctx.money(fare + taxes)))
    doc.blocks.append(("kv", kv))
    doc.blocks.append(("para", {"en": "Please be at the gate at least 30 minutes before departure. Online check-in opens 24 hours before the flight.",
                                "de": "Bitte seien Sie spätestens 30 Minuten vor Abflug am Gate. Der Online-Check-in öffnet 24 Stunden vor dem Flug.",
                                "fr": "Présentez-vous à la porte au moins 30 minutes avant le départ. L'enregistrement en ligne ouvre 24 heures avant le vol.",
                                "es": "Preséntese en la puerta de embarque al menos 30 minutos antes de la salida.",
                                "nl": "Wees uiterlijk 30 minuten voor vertrek bij de gate. Online inchecken opent 24 uur voor vertrek.",
                                "it": "Si presenti al gate almeno 30 minuti prima della partenza."}[ctx.loc.lang]))
    filler(doc, ctx, r.randint(1, 3))
    doc.add("passenger_name", "text", pax, ("Name of the passenger", "Traveller name"))
    doc.add("booking_reference", "text", ref, ("Booking reference (PNR)", "Reservation code"))
    doc.add("flight_number", "text", fno, ("Flight number", "Flight code"))
    doc.add("origin_airport", "text", a1, ("IATA code of the departure airport", "Departure airport code"))
    doc.add("destination_city", "text", c2, ("City the flight arrives in", "Destination city"))
    doc.add("seat", "text", seat, ("Seat number", "Assigned seat"))
    doc.add("departure_datetime", "datetime", dep.strftime("%Y-%m-%dT%H:%M"), ("Departure date and time", "When the flight leaves"))
    doc.add("arrival_time", "time", arr.strftime("%H:%M"), ("Arrival time", "Local time of arrival"))
    doc.add("departure_date", "date", dep.date().isoformat(), ("Date of departure", "Travel date"))
    doc.add("flight_duration", "duration", mins, ("Flight duration in minutes", "How long the flight takes"), unit="minutes")
    money_field(doc, ctx, "base_fare", fare, ("Fare before taxes", "Base fare"))
    money_field(doc, ctx, "total_price", fare + taxes, ("Total price including taxes and fees", "Amount paid in total"))
    return doc


def build_shipping(ctx: Ctx) -> Doc:
    r, L = ctx.rng, ctx.L
    doc = Doc("shipping_notice", {"en": "Shipping notification", "de": "Versandbestätigung", "fr": "Avis d'expédition", "es": "Aviso de envío",
                                  "nl": "Verzendbevestiging", "it": "Avviso di spedizione"}[ctx.loc.lang])
    seller, rec = company(ctx), person(ctx)
    addr, city = address(ctx)
    doc.sender, doc.recipient = seller, rec
    carrier = r.choice(("ParcelJet", "SwiftPost", "EuroCargo Express", "Blue Arrow Freight", "QuickDrop"))
    track = f"{r.choice(('1Z', 'JD', 'PJ', 'EC'))}{r.randint(10 ** 9, 10 ** 12)}"
    ship = rand_date(r)
    eta = ship + dt.timedelta(days=r.randint(1, 6))
    w0 = dt.time(r.randint(8, 14), r.choice((0, 30)))
    w1 = (dt.datetime.combine(ship, w0) + dt.timedelta(hours=r.choice((2, 3, 4)))).time()
    has_window = r.random() < 0.7
    weight = round(r.uniform(0.3, 40), 1)
    pkgs = r.randint(1, 6)
    items = r.sample(PRODUCTS[ctx.loc.lang], r.randint(1, 5))
    order = doc_no(r, "SO")
    ship_t = rand_time(r, 6, 22, 1) if r.random() < 0.6 else None
    kv = [(L("order_no"), order), (L("carrier"), carrier), (L("tracking"), track),
          (L("ship_date"), ctx.datetime(ship, ship_t) if ship_t else ctx.date(ship)), (L("eta"), ctx.date(eta))]
    if has_window:
        kv.append((L("window"), f"{ctx.time(w0)} – {ctx.time(w1)}"))
    kv += [(L("recipient"), rec), ("", addr), (L("packages"), str(pkgs)), (L("weight"), f"{ctx.num(weight, 1)} kg")]
    doc.blocks.append(("kv", kv))
    if r.random() < 0.25:
        items = []                                   # notice without a content list: items_shipped is null
    else:
        doc.blocks.append(("table", [L("description"), L("qty")], [[it, str(r.randint(1, 4))] for it in items]))
    filler(doc, ctx, r.randint(2, 4))
    doc.add("carrier", "text", carrier, ("Shipping carrier", "Delivery company"))
    doc.add("tracking_number", "text", track, ("Parcel tracking number", "Tracking ID"))
    doc.add("order_number", "text", order, ("Order number", "Related order reference"))
    doc.add("recipient_name", "text", rec, ("Name of the recipient", "Who the parcel is addressed to"))
    doc.add("recipient_city", "text", city, ("Destination city", "City of the delivery address"))
    doc.add("ship_date", "date", ship.isoformat(), ("Date the shipment left", "Dispatch date"))
    doc.add("shipped_at", "datetime", f"{ship.isoformat()}T{iso_t(ship_t)}" if ship_t else None,
            ("Date and time the parcel was shipped; null if no time is given", "Dispatch timestamp"))
    doc.add("estimated_delivery_date", "date", eta.isoformat(), ("Expected delivery date", "ETA"))
    doc.add("window_start", "time", iso_t(w0) if has_window else None, ("Start of the delivery time window; null if none", "Earliest delivery time"))
    doc.add("window_end", "time", iso_t(w1) if has_window else None, ("End of the delivery time window", "Latest delivery time"))
    doc.add("window_length", "duration", ((dt.datetime.combine(ship, w1) - dt.datetime.combine(ship, w0)).seconds // 60) / 60 if has_window else None,
            ("Length of the delivery window in hours", "How long the delivery window is"), unit="hours", decimals=2)
    doc.add("transit_days", "duration", (eta - ship).days, ("Days between shipping and expected delivery", "Transit time in days"), unit="days")
    doc.add("package_count", "number", pkgs, ("Number of packages", "How many parcels"), integer=True)
    doc.add("weight_kg", "number", weight, ("Total weight in kilograms", "Shipment weight"), decimals=1, unit="kg")
    doc.add("items_shipped", "list", items or None, ("Items in the shipment, in order", "Products shipped"), items="text")
    return doc


def build_timesheet(ctx: Ctx) -> Doc:
    r, L = ctx.rng, ctx.L
    doc = Doc("timesheet", L("timesheet"))
    emp, mgr, client = person(ctx), person(ctx), company(ctx)
    doc.sender, doc.recipient = emp, mgr
    start = rand_date(r)
    start -= dt.timedelta(days=start.weekday())
    project = f"{r.choice(CO_WORDS)} {r.choice(('Migration', 'Rollout', 'Audit', 'Redesign', 'Support'))}"
    ndays = r.randint(3, 5)
    rows, hours = [], []
    for k in range(ndays):
        d = start + dt.timedelta(days=k)
        a = dt.time(r.randint(7, 10), r.choice((0, 15, 30, 45)))
        mins = r.choice((360, 420, 450, 480, 510, 540))
        b = (dt.datetime.combine(d, a) + dt.timedelta(minutes=mins)).time()
        h = mins / 60
        hours.append(h)
        rows.append([ctx.date(d, "dmy_slash" if ctx.loc.code != "en-US" else "mdy_long"), ctx.time(a), ctx.time(b), ctx.num(h, 2)])
    rate = r.randint(4500, 15000)
    kv = [(L("employee"), emp), (L("project"), project), (L("customer"), client), (L("week_of"), ctx.date(start)), (L("hourly_rate"), ctx.money(rate))]
    doc.blocks.append(("kv", kv))
    doc.blocks.append(("table", [L("day"), L("start"), L("end"), L("hours")], rows))
    show_total = r.random() < 0.6
    tot_kv = [(L("total_hours"), ctx.num(sum(hours), 2))] if show_total else []
    approved = r.random() < 0.6
    if approved:
        tot_kv.append((L("approved_by"), mgr))
    if tot_kv:
        doc.blocks.append(("kv", tot_kv))
    filler(doc, ctx, r.randint(1, 3))
    doc.add("employee_name", "text", emp, ("Name of the employee", "Who logged the hours"))
    doc.add("project_name", "text", project, ("Project the hours are booked on", "Project name"))
    doc.add("client_name", "text", client, ("Client company", "Customer for the project"))
    doc.add("approver", "text", mgr if approved else None, ("Who approved the timesheet; null if not approved", "Approver name"))
    doc.add("week_start", "date", start.isoformat(), ("First day of the week covered", "Week starting date"))
    doc.add("day_hours", "list", [round(h, 2) for h in hours], ("Hours worked on each day, in order", "Daily hours"), items="number", decimals=2)
    doc.add("days_worked", "number", ndays, ("Number of days with hours logged", "How many days were worked"), integer=True)
    doc.add("total_hours", "number", round(sum(hours), 2) if (show_total or ndays <= 3) else None,
            ("Total hours for the week", "Sum of hours; null unless stated"),
            decimals=2, unit="hours")
    money_field(doc, ctx, "hourly_rate", rate, ("Hourly rate", "Rate charged per hour"))
    d0 = rows[0]
    a0 = dt.datetime.strptime(d0[1].replace(" Uhr", ""), "%I:%M %p" if ctx.loc.ampm else "%H:%M").time()
    doc.add("first_day_start", "time", iso_t(a0), ("Start time on the first day", "When work started on the first listed day"))
    doc.add("first_day_hours", "duration", hours[0], ("Hours worked on the first day (end minus start)", "Length of the first day's shift"), unit="hours", decimals=2)
    return doc


def build_payslip(ctx: Ctx) -> Doc:
    r, L = ctx.rng, ctx.L
    doc = Doc("payslip", {"en": "Payslip", "de": "Gehaltsabrechnung", "fr": "Bulletin de paie", "es": "Nómina", "nl": "Loonstrook", "it": "Busta paga"}[ctx.loc.lang])
    emp, employer = person(ctx), company(ctx)
    doc.sender, doc.recipient = employer, emp
    d = rand_date(r)
    p0 = d.replace(day=1)
    p1 = (p0 + dt.timedelta(days=32)).replace(day=1) - dt.timedelta(days=1)
    pay_date = p1 - dt.timedelta(days=r.randint(0, 3))
    gross = r.randint(180000, 750000)
    tax = round(gross * r.uniform(0.08, 0.25))
    social = round(gross * r.uniform(0.06, 0.2))
    bonus = r.choice((0, 0, r.randint(10000, 80000)))
    net = gross + bonus - tax - social
    show_net = r.random() < 0.7
    empno = f"{r.randint(1000, 99999)}"
    acct = iban(r, ctx.loc)
    kv = [(L("employer"), employer), (L("employee"), emp), ({"en": "Employee ID", "de": "Personalnr.", "fr": "Matricule", "es": "N.º empleado", "nl": "Personeelsnr.", "it": "Matricola"}[ctx.loc.lang], empno),
          (L("period"), f"{ctx.date(p0)} – {ctx.date(p1)}"), (L("pay_date"), ctx.date(pay_date))]
    doc.blocks.append(("kv", kv))
    rows = [[L("gross"), ctx.money(gross)]]
    if bonus:
        rows.append(["Bonus", ctx.money(bonus)])
    rows += [[L("income_tax"), ctx.money(tax)], [L("social"), ctx.money(social)]]
    if show_net:
        rows.append([L("net"), ctx.money(net)])
    doc.blocks.append(("table", [L("description"), L("amount")], rows))
    doc.blocks.append(("kv", [("IBAN", acct)]))
    filler(doc, ctx, r.randint(1, 3))
    doc.add("employee_name", "text", emp, ("Name of the employee", "Who is paid"))
    doc.add("employer_name", "text", employer, ("Employer company", "Name of the employer"))
    doc.add("employee_id", "text", empno, ("Employee number", "Staff ID"))
    doc.add("iban", "text", acct, ("Account the salary is paid into", "Employee IBAN"))
    doc.add("period_start", "date", p0.isoformat(), ("First day of the pay period", "Pay period start"))
    doc.add("period_end", "date", p1.isoformat(), ("Last day of the pay period", "Pay period end"))
    doc.add("pay_date", "date", pay_date.isoformat(), ("Date of payment", "When the salary is paid"))
    doc.add("period_length", "duration", (p1 - p0).days, ("Pay period length in days (end date minus start date)", "Days between period start and end"), unit="days")
    money_field(doc, ctx, "gross_pay", gross, ("Gross pay before deductions", "Gross salary"))
    money_field(doc, ctx, "income_tax", tax, ("Income tax withheld", "Tax deducted"))
    money_field(doc, ctx, "bonus", bonus or None, ("Bonus paid this period; null if none", "Bonus amount"))
    money_field(doc, ctx, "net_pay", net if (show_net or not bonus) else None,
                ("Net pay after deductions", "Amount paid out"))
    doc.add("deductions", "list", [round(tax / 100, 2), round(social / 100, 2)], ("Each deduction amount, in order", "Deducted amounts"), items="number", decimals=2)
    return doc


TX_DESC = {"en": ("Card payment GROCER MART", "Salary", "Rent", "Transfer to savings", "Electricity direct debit", "ATM withdrawal", "Online shop refund",
                  "Mobile phone bill", "Restaurant Lakeside", "Insurance premium", "Fuel station 24", "Gym membership"),
           "de": ("Kartenzahlung SUPERMARKT", "Gehalt", "Miete", "Umbuchung Sparkonto", "Lastschrift Stromversorger", "Bargeldabhebung", "Gutschrift Onlineshop",
                  "Mobilfunkrechnung", "Restaurant Seeblick", "Versicherungsbeitrag", "Tankstelle"),
           "fr": ("Paiement carte SUPERMARCHÉ", "Salaire", "Loyer", "Virement épargne", "Prélèvement électricité", "Retrait DAB", "Remboursement boutique en ligne",
                  "Facture mobile", "Restaurant du Port", "Assurance habitation"),
           "es": ("Pago con tarjeta SUPERMERCADO", "Nómina", "Alquiler", "Traspaso a ahorro", "Recibo luz", "Retirada cajero", "Devolución tienda online",
                  "Factura móvil", "Restaurante La Plaza", "Seguro hogar"),
           "nl": ("Pinbetaling SUPERMARKT", "Salaris", "Huur", "Naar spaarrekening", "Incasso energie", "Geldopname", "Terugbetaling webwinkel",
                  "Telefoonrekening", "Restaurant De Haven", "Zorgverzekering"),
           "it": ("Pagamento POS SUPERMERCATO", "Stipendio", "Affitto", "Giroconto risparmio", "Addebito luce", "Prelievo bancomat", "Rimborso negozio online",
                  "Bolletta telefono", "Ristorante Il Porto", "Assicurazione casa")}


def build_bank(ctx: Ctx) -> Doc:
    r, L = ctx.rng, ctx.L
    doc = Doc("bank_statement", L("statement"))
    holder = person(ctx)
    bank = f"{r.choice(CO_WORDS)} {r.choice(('Bank', 'Savings Bank', 'Credit Union')) if ctx.loc.lang == 'en' else r.choice(('Bank', 'Banca', 'Banco', 'Sparkasse', 'Crédit'))}"
    doc.sender, doc.recipient = bank, holder
    acct = iban(r, ctx.loc)
    p0 = rand_date(r)
    p1 = p0 + dt.timedelta(days=r.choice((29, 30, 27, 13)))
    n = r.randint(3, 12)
    descs = r.sample(TX_DESC[ctx.loc.lang], min(n, len(TX_DESC[ctx.loc.lang])))
    dates = sorted(p0 + dt.timedelta(days=r.randint(0, (p1 - p0).days)) for _ in descs)
    opening = r.randint(20000, 900000)
    bal, rows, amts = opening, [], []
    for d, ds in zip(dates, descs):
        a = r.randint(250, 250000) * (1 if ds in TX_DESC[ctx.loc.lang][1:2] or r.random() < 0.2 else -1)
        bal += a
        amts.append(a)
        rows.append([ctx.date(d), ds, ("+" if a > 0 else "-") + ctx.num(abs(a) / 100, 2)])
    closing = bal
    neg_close = closing < 0
    doc.blocks.append(("kv", [(L("bank"), bank), (L("account_holder"), holder), ("IBAN", acct),
                              (L("period"), f"{ctx.date(p0)} – {ctx.date(p1)}"), (L("opening"), ctx.money(opening))]))
    doc.blocks.append(("table", [L("date"), L("description"), L("amount")], rows))
    if not neg_close:
        doc.blocks.append(("kv", [(L("closing"), ctx.money(closing))]))
    filler(doc, ctx, r.randint(1, 3))
    doc.add("account_holder", "text", holder, ("Name of the account holder", "Whose account this is"))
    doc.add("bank_name", "text", bank, ("Name of the bank", "Issuing bank"))
    doc.add("iban", "text", acct, ("Account IBAN", "Account number (IBAN)"))
    doc.add("period_start", "date", p0.isoformat(), ("Start of the statement period", "Statement from"))
    doc.add("period_end", "date", p1.isoformat(), ("End of the statement period", "Statement to"))
    doc.add("statement_days", "duration", (p1 - p0).days, ("Length of the statement period in days (end minus start)", "Period length"), unit="days")
    money_field(doc, ctx, "opening_balance", opening, ("Balance at the start of the period", "Opening balance"))
    money_field(doc, ctx, "closing_balance", None if neg_close else closing, ("Balance at the end of the period", "Closing balance; null if not shown"))
    doc.add("transaction_count", "number", len(descs), ("Number of transactions listed", "How many bookings"), integer=True)
    doc.add("transaction_descriptions", "list", descs, ("Description of each transaction, in order", "Booking texts"), items="text")
    doc.add("first_transaction_date", "date", dates[0].isoformat(), ("Date of the first transaction", "Earliest booking date"))
    doc.add("transaction_amounts", "list", [round(a / 100, 2) for a in amts], ("Signed amount of each transaction, in order (debits negative)", "Transaction amounts"),
            items="number", decimals=2)
    return doc


def build_utility(ctx: Ctx) -> Doc:
    r, L = ctx.rng, ctx.L
    kind_word = r.choice(("electricity", "gas", "water"))
    doc = Doc("utility_bill", {"en": f"{kind_word.capitalize()} bill", "de": "Stromrechnung", "fr": "Facture d'électricité", "es": "Factura de luz",
                               "nl": "Energierekening", "it": "Bolletta luce"}[ctx.loc.lang])
    prov = company(ctx)
    holder = person(ctx)
    addr, city = address(ctx)
    doc.sender, doc.recipient = prov, holder
    cust = f"{r.randint(10 ** 7, 10 ** 9)}"
    p0 = rand_date(r)
    p1 = p0 + dt.timedelta(days=r.choice((30, 31, 59, 61, 90)))
    prev = r.randint(1000, 90000)
    used = r.randint(80, 1500)
    curr = prev + used
    unit_price = r.randint(18, 45)  # cents per unit
    energy = used * unit_price
    standing = r.randint(800, 4000)
    tax = round((energy + standing) * r.choice(TAX_RATES[ctx.loc.code]) / 100)
    due_amt = energy + standing + tax
    due = p1 + dt.timedelta(days=r.choice((14, 21, 30)))
    tariff = r.choice(("Green Fix 24", "Standard Variable", "EcoFlex", "Night Saver"))
    unit_word = "kWh" if kind_word != "water" or ctx.loc.lang != "en" else "m3"
    doc.blocks.append(("kv", [(L("provider"), prov), (L("customer_no"), cust), (L("account_holder"), holder), ("", addr),
                              (L("billing_period"), f"{ctx.date(p0)} – {ctx.date(p1)}"), (L("tariff"), tariff)]))
    doc.blocks.append(("kv", [(L("meter_prev"), f"{prev} {unit_word}"), (L("meter_curr"), f"{curr} {unit_word}")]))
    rows = [[f"{unit_word} x {ctx.num(unit_price / 100, 2)}", ctx.money(energy)], ["Standing charge" if ctx.loc.lang == "en" else "Grundpreis" if ctx.loc.lang == "de" else "Abonnement" if ctx.loc.lang == "fr" else "Término fijo" if ctx.loc.lang == "es" else "Vastrecht" if ctx.loc.lang == "nl" else "Quota fissa", ctx.money(standing)],
            [L("tax"), ctx.money(tax)]]
    show_due = r.random() < 0.7
    if show_due:
        rows.append([L("amount_due"), ctx.money(due_amt)])
    doc.blocks.append(("table", [L("description"), L("amount")], rows))
    doc.blocks.append(("kv", [(L("due_date"), ctx.date(due))]))
    filler(doc, ctx, r.randint(2, 4))
    doc.add("provider_name", "text", prov, ("Utility company", "Supplier name"))
    doc.add("customer_number", "text", cust, ("Customer account number", "Customer number"))
    doc.add("account_holder", "text", holder, ("Name on the bill", "Account holder"))
    doc.add("tariff_name", "text", tariff, ("Name of the tariff", "Price plan"))
    doc.add("service_city", "text", city, ("City of the supply address", "Where the service is delivered"))
    doc.add("period_start", "date", p0.isoformat(), ("Start of the billing period", "Billing from"))
    doc.add("due_date", "date", due.isoformat(), ("Payment due date", "Pay by"))
    doc.add("billing_days", "duration", (p1 - p0).days, ("Billing period length in days (end minus start)", "Days billed"), unit="days")
    doc.add("consumption", "number", used, ("Consumption in the period (current minus previous reading)", "Units used"), decimals=0, unit=unit_word)
    doc.add("current_reading", "number", curr, ("Current meter reading", "Meter reading at the end"), decimals=0)
    money_field(doc, ctx, "amount_due", due_amt, ("Total amount to pay", "Amount due"))
    money_field(doc, ctx, "standing_charge", standing, ("Fixed standing charge", "Base fee"))
    doc.add("charge_amounts", "list", [round(energy / 100, 2), round(standing / 100, 2), round(tax / 100, 2)], ("Each charge line amount, in order", "Charges"),
            items="number", decimals=2)
    return doc


EVENTS = ("Spring Jazz Night", "The Velvet Owls – Live", "City Marathon Expo", "Symphony No. 5 Gala", "Comedy Club Late Show", "Indie Film Festival Opening",
          "Data Summit 2026", "Harbor Lights Concert")


def build_ticket(ctx: Ctx) -> Doc:
    r, L = ctx.rng, ctx.L
    doc = Doc("event_ticket", {"en": "E-Ticket", "de": "Eintrittskarte", "fr": "Billet électronique", "es": "Entrada", "nl": "E-ticket", "it": "Biglietto"}[ctx.loc.lang])
    holder = person(ctx)
    event = r.choice(EVENTS)
    venue = f"{r.choice(CO_WORDS)} {r.choice(('Arena', 'Hall', 'Theatre', 'Pavilion', 'Stadium'))}"
    doc.sender, doc.recipient = venue, holder
    d = rand_date(r)
    doors = dt.time(r.randint(17, 20), r.choice((0, 30)))
    start = (dt.datetime.combine(d, doors) + dt.timedelta(minutes=r.choice((30, 45, 60)))).time()
    length = r.choice((90, 120, 150, 165, 180))
    end = (dt.datetime.combine(d, start) + dt.timedelta(minutes=length)).time()
    show_end = r.random() < 0.5
    sec, row, seat = r.choice("ABCDEFGH") + str(r.randint(1, 12)), str(r.randint(1, 30)), str(r.randint(1, 40))
    price, fee = r.randint(1900, 14900), r.choice((0, r.randint(150, 650)))
    order = doc_no(r, "T")
    joined = r.random() < 0.5                       # "Date: 14.03.2026, 20:00" instead of separate date and start lines
    ordered = d - dt.timedelta(days=r.randint(1, 60))
    no_year = ctx.loc.lang == "en" and ordered.year == d.year and r.random() < 0.5   # "Saturday, March 14": year from the reference date
    if no_year:
        doc.reference_date = ordered
        m = MONTH_NAMES[d.month - 1]
        date_txt = f"{WEEKDAYS[d.weekday()]}, {m} {d.day}" if ctx.loc.code == "en-US" else f"{WEEKDAYS[d.weekday()]} {d.day} {m}"
        date_txt = date_txt + (f" at {ctx.time(start)}" if joined else "")
    else:
        date_txt = ctx.datetime(d, start) if joined else ctx.date(d)
    kv = [(L("event"), event), (L("venue"), venue), (L("date"), date_txt), (L("doors"), ctx.time(doors))]
    if not joined:
        kv.append((L("start"), ctx.time(start)))
    if show_end:
        kv.append((L("end"), ctx.time(end)))
    kv += [(L("ticket_holder"), holder), (L("section"), sec), (L("row"), row), (L("seat"), seat), (L("price"), ctx.money(price))]
    if fee:
        kv.append((L("booking_fee"), ctx.money(fee)))
    kv.append((L("order_no"), order))
    doc.blocks.append(("kv", kv))
    dur_written = ctx.loc.lang == "en" and not show_end and r.random() < 0.6
    if dur_written:
        doc.blocks.append(("para", f"Running time: approx. {length // 60} hours {length % 60} minutes, including one interval." if length % 60
                           else f"Running time: approx. {length // 60} hours, including one interval."))
    filler(doc, ctx, r.randint(2, 4))
    doc.add("event_name", "text", event, ("Name of the event", "What the ticket is for"))
    doc.add("venue", "text", venue, ("Venue name", "Where the event takes place"))
    doc.add("ticket_holder", "text", holder, ("Name on the ticket", "Ticket holder"))
    doc.add("section", "text", sec, ("Seating section or block", "Section"))
    doc.add("order_number", "text", order, ("Order number", "Booking number"))
    doc.add("event_date", "date", d.isoformat(), ("Date of the event", "Event date"))
    doc.add("doors_open", "time", iso_t(doors), ("When doors open", "Admission time"))
    doc.add("start_datetime", "datetime", f"{d.isoformat()}T{iso_t(start)}" if joined else None,
            ("Event date and start time together; null unless written together", "When the event starts (date and time)"))
    doc.add("start_time", "time", iso_t(start), ("Start time of the show", "When the event begins"))
    doc.add("event_duration", "duration", length if (show_end or dur_written) else None,
            ("Running time in minutes; null if not derivable", "How long the event lasts"), unit="minutes")
    money_field(doc, ctx, "ticket_price", price, ("Face value of the ticket", "Ticket price"))
    money_field(doc, ctx, "booking_fee", fee or None, ("Booking or service fee; null if none", "Fee"))
    money_field(doc, ctx, "total_paid", price + fee, ("Total paid for the ticket including fees", "Total price"))
    doc.add("row_number", "number", int(row), ("Row number", "Row"), integer=True)
    return doc


AGENDA = {"en": ("Budget review", "Hiring plan", "Q3 roadmap", "Customer feedback", "Release schedule", "Office move", "Vendor selection"),
          "de": ("Budgetplanung", "Personalplanung", "Roadmap Q3", "Kundenfeedback", "Releaseplan", "Umzug Büro"),
          "fr": ("Revue du budget", "Plan de recrutement", "Feuille de route T3", "Retours clients", "Calendrier de livraison"),
          "es": ("Revisión del presupuesto", "Plan de contratación", "Hoja de ruta T3", "Opiniones de clientes", "Calendario de entregas"),
          "nl": ("Budgetoverzicht", "Wervingsplan", "Roadmap Q3", "Klantfeedback", "Releaseplanning"),
          "it": ("Revisione del budget", "Piano assunzioni", "Roadmap Q3", "Feedback clienti", "Calendario rilasci")}
WEEKDAYS = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()


def build_meeting(ctx: Ctx) -> Doc:
    r, L = ctx.rng, ctx.L
    org = person(ctx)
    comp = company(ctx)
    doc = Doc("meeting_email", f"{L('meeting')} – {comp}")
    doc.sender, doc.recipient = org, person(ctx)
    sent = rand_date(r)
    while sent.weekday() > 4:
        sent += dt.timedelta(days=1)
    start = rand_time(r, 8, 17, 15)
    mins = r.choice((30, 45, 60, 90, 120))
    end = (dt.datetime.combine(sent, start) + dt.timedelta(minutes=mins)).time()
    pool = [p for p in dict.fromkeys(person(ctx) for _ in range(10)) if p not in (org, doc.recipient)]
    attendees = r.sample(pool, min(len(pool), r.randint(2, 5)))
    room = r.choice(("Room 412", "Boardroom", "Meeting room Atlas", "Video call", "Room B-201"))
    agenda = r.sample(AGENDA[ctx.loc.lang], r.randint(2, 4))
    relative = ctx.loc.lang == "en" and r.random() < 0.75
    if relative:
        mode = r.choice(("tomorrow", "next", "in"))
        if mode == "tomorrow":
            mdate, phrase = sent + dt.timedelta(days=1), "tomorrow"
        elif mode == "next":
            wd = r.randint(0, 4)
            mdate = sent + dt.timedelta(days=((wd - sent.weekday()) % 7) or 7)
            phrase = f"next {WEEKDAYS[wd]}"
        else:
            k = r.randint(2, 9)
            mdate, phrase = sent + dt.timedelta(days=k), f"in {k} days"
        doc.reference_date = sent
        when = f"{phrase} at {ctx.time(start)}"
    else:
        mdate = sent + dt.timedelta(days=r.randint(1, 20))
        when = ctx.datetime(mdate, start)
    show_end = r.random() < 0.6
    dur_en = ctx.loc.lang == "en" and r.random() < 0.6
    lang = ctx.loc.lang
    lines = {"en": f"I would like to invite you to a meeting {when}" + (f" (until {ctx.time(end)})" if show_end else "") + f" in {room}."
                   + (f" It should take about {mins} minutes." if dur_en else ""),
             "de": f"ich lade Sie herzlich zu einer Besprechung am {when} ein" + (f" (bis {ctx.time(end)})" if show_end else "") + f", Ort: {room}.",
             "fr": f"je vous invite à une réunion le {when}" + (f" (jusqu'à {ctx.time(end)})" if show_end else "") + f", lieu : {room}.",
             "es": f"le invito a una reunión el {when}" + (f" (hasta las {ctx.time(end)})" if show_end else "") + f", en {room}.",
             "nl": f"graag nodig ik u uit voor een overleg op {when}" + (f" (tot {ctx.time(end)})" if show_end else "") + f", locatie: {room}.",
             "it": f"la invito a una riunione il {when}" + (f" (fino alle {ctx.time(end)})" if show_end else "") + f", luogo: {room}."}[lang]
    doc.blocks.append(("para", lines))
    doc.blocks.append(("kv", [(L("organizer"), f"{org}, {comp}"), (L("location"), room), (L("attendees"), ", ".join(attendees))]))
    if r.random() < 0.3:
        agenda = []                                  # no agenda: agenda_items is null
    else:
        doc.blocks.append(("para", f"{L('agenda')}:\n" + "\n".join(f"{i + 1}. {a}" for i, a in enumerate(agenda))))
    filler_txt = {"en": "Please let me know if the time does not work for you, and send any documents you want to discuss beforehand.",
                  "de": "Bitte geben Sie mir Bescheid, falls der Termin nicht passt, und schicken Sie Unterlagen gerne vorab.",
                  "fr": "Merci de me prévenir si l'horaire ne vous convient pas et d'envoyer vos documents à l'avance.",
                  "es": "Avíseme si el horario no le viene bien y envíe la documentación con antelación.",
                  "nl": "Laat het me weten als het tijdstip niet uitkomt en stuur eventuele stukken vooraf.",
                  "it": "Mi faccia sapere se l'orario non va bene e invii eventuali documenti in anticipo."}[lang]
    doc.blocks.append(("para", filler_txt))
    doc.add("organizer", "text", org, ("Who organizes the meeting", "Meeting organizer"))
    doc.add("organizer_company", "text", comp, ("Organizer's company", "Company of the sender"))
    doc.add("location", "text", room, ("Meeting location", "Where the meeting is held"))
    doc.add("attendees", "list", attendees, ("People invited, in order", "Attendee names"), items="text")
    doc.add("agenda_items", "list", agenda or None, ("Agenda topics, in order", "Points on the agenda"), items="text")
    doc.add("meeting_date", "date", mdate.isoformat(), ("Date of the meeting", "Meeting day"))
    doc.add("start_time", "time", iso_t(start), ("Start time", "When the meeting begins"))
    doc.add("start_datetime", "datetime", f"{mdate.isoformat()}T{iso_t(start)}", ("Start date and time", "When the meeting starts"))
    doc.add("end_time", "time", iso_t(end) if show_end else None, ("End time; null if not given", "When the meeting ends"))
    doc.add("meeting_length", "duration", mins if (show_end or dur_en) else None, ("Meeting length in minutes", "Planned duration"), unit="minutes")
    doc.add("attendee_count", "number", len(attendees), ("Number of people invited (excluding the organizer)", "How many attendees"), integer=True)
    return doc


BUILDERS = {**{k: (lambda c, k=k: build_commercial(c, k)) for k in COMMERCIAL},
            "hotel_booking": build_hotel, "flight_booking": build_flight, "shipping_notice": build_shipping, "timesheet": build_timesheet,
            "payslip": build_payslip, "bank_statement": build_bank, "utility_bill": build_utility, "event_ticket": build_ticket,
            "meeting_email": build_meeting}
KINDS = tuple(BUILDERS)
LAYOUTS = ("kv", "aligned", "pipe", "email", "mixed")


# --------------------------------------------------------------------------- rendering
def render_kv(pairs, style: str) -> str:
    pairs = [(k, v) for k, v in pairs]
    if style == "aligned":
        w = max(len(k) for k, _ in pairs) + 3
        return "\n".join((f"{k:<{w}}{v}" if k else f"{'':<{w}}{v}") for k, v in pairs)
    if style == "pipe":
        return "\n".join(f"| {k} | {v} |" for k, v in pairs)
    if style == "email":
        return "\n".join(f"- {k}: {v}" if k else f"  {v}" for k, v in pairs)
    return "\n".join(f"{k}: {v}" if k else v for k, v in pairs)


def render_table(headers, rows, style: str) -> str:
    if style == "pipe":
        return "\n".join(["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
                         + ["| " + " | ".join(r) + " |" for r in rows])
    if style in ("aligned", "kv"):
        ws = [max(len(x) for x in col) + 2 for col in zip(headers, *rows)]
        return "\n".join("".join(c.ljust(w) for c, w in zip(r, ws)).rstrip() for r in [headers] + rows)
    return "\n".join("- " + " | ".join(r) for r in rows)


def render(doc: Doc, ctx: Ctx, layout: str) -> str:
    r = ctx.rng
    out = []
    lang = ctx.loc.lang
    if layout == "email" or doc.kind == "meeting_email":
        sent = doc.reference_date
        out.append(f"From: {doc.sender} <{email_of(doc.sender, doc.sender if doc.kind != 'meeting_email' else LAST[lang][0])}>")
        out.append(f"To: {doc.recipient}")
        out.append(f"Subject: {doc.title}")
        if sent:
            out.append(f"Date: {WEEKDAYS[sent.weekday()]}, {fmt_date(sent, 'dmy_long' if ctx.loc.code != 'en-US' else 'mdy_long')}")
        out.append("")
        out.append(r.choice(GREETING[lang]).format(n=doc.recipient.split()[0]))
        out.append("")
        if doc.kind != "meeting_email":
            out.append(r.choice(INTRO[lang]))
            out.append("")
    else:
        out.append(doc.title.upper() if r.random() < 0.5 else doc.title)
        out.append("")
    for b in doc.blocks:
        style = r.choice(("kv", "aligned", "pipe", "email")) if layout == "mixed" else layout
        if b[0] == "kv":
            out.append(render_kv(b[1], style if doc.kind != "meeting_email" else "email"))
        elif b[0] == "table":
            out.append(render_table(b[1], b[2], style))
        else:
            out.append(b[1])
        out.append("")
    if layout == "email" or doc.kind == "meeting_email":
        out += [r.choice(CLOSING[lang]), doc.sender]
    return "\n".join(out).strip() + "\n"


# --------------------------------------------------------------------------- field selection and checks
def select_fields(doc: Doc, r: random.Random) -> list[Field]:
    names = [f.name for f in doc.fields]
    assert len(names) == len(set(names)), f"duplicate field names in {doc.kind}: {names}"
    present = [f for f in doc.fields if f.value is not None and not (f.type == "list" and not f.value)]
    nulls = [f for f in doc.fields if f not in present]
    k = r.randint(4, 9)
    n_null = min(len(nulls), k // 2, sum(r.random() < 0.45 for _ in range(k)))   # ~20% of fields, at most half a document
    chosen = r.sample(nulls, n_null)
    pool = list(present)
    while len(chosen) < k and pool:
        types = sorted({f.type for f in pool})
        t = r.choices(types, weights=[TYPE_WEIGHT[x] for x in types])[0]
        f = r.choice([f for f in pool if f.type == t])
        pool.remove(f)
        chosen.append(f)
    r.shuffle(chosen)
    return chosen


def check_row(row: dict):
    state, fields, gold = row["request"]["state"], row["request"]["fields"], row["gold"]
    assert set(fields) == set(gold) and 4 <= len(fields) <= 9
    for name, spec in fields.items():
        assert re.fullmatch(r"[a-z][a-z0-9_]*", name), name
        assert set(spec) <= SPEC_KEYS and spec["type"] in TYPE_TARGET and spec["instructions"].strip(), spec
        v = gold[name]["value"]
        if v is None:
            continue
        t = spec["type"]
        if t == "text":
            assert isinstance(v, str) and v and v in state, (name, v)
        elif t in ("number", "duration"):
            assert isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v), (name, v)
        elif t == "date":
            assert dt.date.fromisoformat(v).isoformat() == v
        elif t == "time":
            assert re.fullmatch(r"\d{2}:\d{2}", v) and dt.time.fromisoformat(v)
        elif t == "datetime":
            assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}", v) and dt.datetime.fromisoformat(v)
        else:
            assert t == "list" and isinstance(v, list) and v, (name, v)
            if spec["items"] == "text":
                assert all(isinstance(x, str) and x in state for x in v), (name, v)
                at = 0
                for x in v:                      # items occur in document order
                    at = state.find(x, at)
                    assert at >= 0, (name, x, v)
                    at += len(x)
            else:
                assert spec["items"] == "number" and all(isinstance(x, (int, float)) and math.isfinite(x) for x in v)
    if "reference_date" in row["request"]:
        dt.date.fromisoformat(row["request"]["reference_date"])


def make_row(i: int, seed: int) -> dict:
    doc_seed = seed * 1_000_003 + i
    r = random.Random(doc_seed)
    loc = LOCALES[r.choice(tuple(LOCALES))]
    kind = r.choice(KINDS)
    ctx = Ctx(r, loc)
    doc = BUILDERS[kind](ctx)
    layout = r.choice(LAYOUTS)
    state = render(doc, ctx, layout)
    chosen = select_fields(doc, r)
    fields, gold = {}, {}
    for f in chosen:
        spec = {"type": f.type, **f.spec, "instructions": r.choice(f.instructions)}
        fields[f.name] = spec
        val = f.value
        if f.type == "number" and isinstance(val, float) and "integer" in spec:
            val = int(val)
        if f.type == "duration" and isinstance(val, float) and val == int(val):
            val = int(val)
        gold[f.name] = {"value": val}
    request = {"state": state, "fields": fields}
    if doc.reference_date:
        request["reference_date"] = doc.reference_date.isoformat()
    row = {"id": f"synth-{i:06d}", "source": "synth", "request": request, "gold": gold,
           "meta": {"kind": kind, "locale": loc.code, "seed": doc_seed, "layout": layout}}
    check_row(row)
    return row


def generate(n: int, seed: int) -> list[dict]:
    """Rows 0..n-1 of the given seed; row i depends only on (seed, i)."""
    assert n >= 0
    return [make_row(i, seed) for i in range(n)]


def main(n: int = 15000, seed: int = 0, out: str = "synth.jsonl.gz"):
    """Write n synthetic documents as gzip JSONL.

    Args:
        n: number of documents.
        seed: generator seed.
        out: output path (.jsonl.gz).
    """
    assert out.endswith(".jsonl.gz"), out
    rows = generate(n, seed)
    with gzip.open(out, "wt", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    from jsonargparse import CLI
    CLI(main, as_positional=False)
